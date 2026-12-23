"""03f 独立复核。候选枚举、阈值、目标与按层四步计算均不调用正式搜索。"""
import math
from time import perf_counter

import torch

from attribution_reference import gin_explicit
from receiver_reference import explicit


NAMES = tuple(f"blocks.{i}.mlp.{j}" for i in range(4) for j in [2, 5])
METHODS = ("A", "Sa", "Ha", "Ea", "V", "S", "H", "E")


def decode(original, setting):
    scale = [1, .75, 4/3, .5, 2, .25, 4]
    thresholds, values = {}, {}
    for name, (a, t) in zip(NAMES, setting, strict=True):
        thresholds[name] = torch.clip(original[name]*scale[a], min=1e-3)
        values[name] = torch.full((len(original[name]),), t, dtype=torch.int8)
    return thresholds, values


def energy(z, y):
    if not y.square().sum() > 0:
        raise ValueError("无有效教师能量")
    return float(torch.sum(torch.square(y-z)) / torch.sum(torch.square(y)))


def scores(z, y, layer_loss):
    raw = energy(z, y)
    adjusted = energy(z-z.sum(1)[:, None]/z.shape[1], y-y.sum(1)[:, None]/y.shape[1])
    answer = dict(E=raw, cE=adjusted, H=layer_loss)
    if not all(0 <= v < math.inf for v in answer.values()):
        raise ValueError("复算目标非有限")
    return answer


def hidden_sums(events, thresholds, targets):
    return [(float(((events[k]*thresholds[k]/4)-targets[k]).square().sum()),
             float(targets[k].square().sum())) for k in NAMES]


def hidden_loss(energies):
    return sum(n / d for n, d in energies) / len(energies)


@torch.no_grad()
def search(w, graph, base, log=None):
    if "y" in graph or graph.x.dtype != torch.double or graph.x.device.type != "cpu":
        raise ValueError("只允许无标签 CPU 双精度复算")
    start = perf_counter()
    y, hidden = gin_explicit(w, graph)
    tables = {}
    detail = dict(teacher_seconds=perf_counter()-start, nodes=graph.num_nodes, arms={})
    for name in METHODS:
        before = perf_counter()
        path = []
        moves = []
        key = "E" if name.startswith("E") else "H" if name.startswith("H") else "cE"

        def trial(settings):
            theta, codes = decode(base, settings)
            # lookup 已给全，03e 的逐通道搜索不会被调用。
            raw, _, events = explicit(w, graph, theta, "M", lookup=codes)
            b = (y-raw).sum(dim=0)/graph.num_graphs
            h = hidden_loss(hidden_sums(events, theta, hidden))
            obj = scores(raw+b, y, h)
            if name != "A":
                path.append(obj[key])
            return obj[key], list(settings), b, obj

        incumbent = trial([(0, 0)] * 8)
        for j in (0, 1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1, 0):
            if name == "A" or name == "V" and j == 0:
                continue
            fixed = incumbent[1]
            options = [incumbent]
            for level in range(1 if name == "V" else 7):
                for t in ([0] if j == 0 or name.endswith("a") else [0, -2, 2, -4, 4]):
                    if (level, t) == fixed[j]:
                        continue
                    setting = fixed.copy()
                    setting[j] = (level, t)
                    options.append(trial(setting))
            # Python 的 min 对并列取首项。缓存的当前项始终排在最前。
            incumbent = min(options, key=lambda entry: entry[0])
            moves.append([j, *incumbent[1][j]])
        _, final, b, result = incumbent
        tables[name] = dict(choice=tuple(final), offset=b)
        detail["arms"][name] = dict(moves=moves, costs=path, scores=result,
                                    seconds=perf_counter()-before)
        if log:
            log(name, len(path), detail["arms"][name]["seconds"])
    return tables, detail
