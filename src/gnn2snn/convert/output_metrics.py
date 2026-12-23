"""03f 封表后的调试评测。整批汇总三项偏差与交叉项，不按小批平均。"""
import math
from collections import defaultdict
from copy import copy

import torch

from gnn2snn.convert.diagnosis import trace
from gnn2snn.convert.output_search import ARMS, SITES, check_choice, materialize, run
from gnn2snn.convert.receiver_metrics import counts, layer_totals, operations, ratios
from gnn2snn.convert.receiver_timing import clock, target

PAIRS = ("A", "H", "E", "Sa", "V")
TERMS = ("clip2", "round2", "timing2", "clip_round", "clip_timing", "round_timing")


def check_split(stats):
    terms = [stats[k] for k in TERMS]
    if (min(terms[:3]+[stats["total2"]]) < 0 or not all(map(math.isfinite, terms+[stats["total2"]]))
            or abs(sum(terms)-stats["total2"]) > 1e-9 + 1e-10*sum(map(abs, terms))):
        raise ValueError("活性误差三项与交叉项不守恒")


def decompose(entry, theta):
    q, total = target(entry["currents"], theta)
    n = torch.stack(entry["events"]).sum(0, dtype=torch.int16)
    t = theta.double()
    v = (total/4).clamp_min(0)
    clip = torch.minimum(v, t)
    x, y, z = clip-v, q*(t/4)-clip, (n-q)*(t/4)
    sums = torch.stack([p.square().sum() for p in (x, y, z)] +
                       [2*(a*b).sum() for a, b in ((x, y), (x, z), (y, z))] +
                       [(n*(t/4)-v).square().sum()])
    stats = dict(zip((*TERMS, "total2"), sums.tolist(), strict=True))
    check_split(stats)
    return stats


@torch.no_grad()
def evaluate(model, batches, base, plans, *, old_offset=None, historical=None):
    """100 的旧平移只作用于同一份 A 原输出。101 只重放既有 M。"""
    if set(plans) != set(ARMS) or (old_offset is None) == (historical is None):
        raise ValueError("方案未齐或跨批参照不符")
    dev = base[SITES[0]].device
    start = clock(dev)
    active = ARMS if historical is None else (*ARMS, "M")
    params = {}
    for arm in ARMS:
        p = plans[arm]
        check_choice(arm, p["choice"])
        params[arm] = (*materialize(base, p["choice"]), p["offset"])
    if historical is not None:
        params["M"] = (base, historical["codes"], historical["offset"])
    summary = {a: {k: defaultdict(int) for k in SITES} for a in active}
    logits, times, readings, shapes = defaultdict(list), defaultdict(float), defaultdict(float), []
    for _, batch in batches:
        labels = batch.y
        if labels.shape != (batch.num_graphs,):
            raise ValueError("标签形状错误")
        b = copy(batch)
        del b["y"]
        ref, hidden = trace(model, b)
        logits["ref"].append(ref)
        logits["labels"].append(labels)
        degrees = torch.bincount(b.edge_index[0], minlength=b.num_nodes)
        shapes.append((b.num_nodes, b.num_graphs, b.edge_index.size(1)))
        for name, (theta, codes, offset) in params.items():
            before = clock(dev)
            z, entries = run(model, b, theta, codes, name == "A")
            logits[name].append(z+offset)
            stamp = clock(dev)
            times[name] += stamp-before
            if name == "A" and old_offset is not None:
                logits["legacy"].append(z+old_offset)
            for k, entry in entries.items():
                totals = layer_totals(entry, theta[k], hidden[k], degrees, name == "A")
                totals.update(decompose(entry, theta[k]))
                dest = summary[name][k]
                for key, value in totals.items():
                    dest[key] = max(dest[key], value) if key.startswith("max_") else dest[key]+value
            del entry, entries, z
            readings[name] += clock(dev)-stamp
    n, size, e = map(sum, zip(*shapes, strict=True))
    shape = dict(nodes=n, graphs=size, edges=e, features=b.x.shape[1],
                 width=model.cfg.width, classes=model.cfg.classes)
    y, ref = torch.cat(logits["labels"]), torch.cat(logits["ref"])
    results, hits = {}, {}
    for arm, layers in summary.items():
        score, hits[arm] = counts(ref, y, torch.cat(logits[arm]))
        for v in layers.values():
            check_split(v)
            v.update(ratios(v))
        h = sum(layers[k]["error"] for k in SITES)/len(SITES)
        results[arm] = dict(score=score, H=h, layers=layers, ops=operations(layers, shape),
                            forward_seconds=times[arm], measurement_seconds=readings[arm])
    diff = torch.stack([hits["S"]-hits[a] for a in PAIRS], dim=1).cpu()
    legacy = None if old_offset is None else counts(ref, y, torch.cat(logits["legacy"]))[0]
    return dict(shape=shape, arms=results, seconds=clock(dev)-start, legacy_offset=legacy), diff
