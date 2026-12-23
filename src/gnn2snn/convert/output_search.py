"""03f。逐层枚举同一因果模型的参数，只允许在无标签的校准批上选档。"""
import math
from itertools import product

import torch

from gnn2snn.convert.diagnosis import bias, trace
from gnn2snn.convert.receiver_timing import SITES, check_inputs, clock, simulate

ALPHAS = (1., 3/4, 4/3, 1/2, 2., 1/4, 4.)
CODES = (0, -2, 2, -4, 4)  # λ × 8
ORDER = (*range(8), *range(6, -1, -1))
ZERO = ((0, 0),) * 8  # 存 α 在 ALPHAS 中的下标和 λ 的整数编码
TARGET = {"Sa": "cE", "Ha": "H", "Ea": "E", "V": "cE", "S": "cE", "H": "H", "E": "E"}
NEW = tuple(TARGET)
ARMS = ("A", *NEW)
BUDGET = dict(Sa=91, Ha=91, Ea=91, V=53, S=455, H=455, E=455)
METRICS = ("E", "cE", "H")


def grid(arm, site):
    if arm not in ARMS or site not in range(8):
        raise ValueError("未知方法或位置")
    levels = (0,) if arm in ("A", "V") else range(len(ALPHAS))
    ticks = CODES if site and arm in ("V", "S", "E", "H") else (0,)
    return tuple(product(levels, ticks))


def check_choice(arm, choice):
    if len(choice) != 8:
        raise ValueError("参数表缺层")
    for site, pair in enumerate(choice):
        if any(type(i) is not int for i in pair) or tuple(pair) not in grid(arm, site):
            raise ValueError("层尺度或接收时机越界")


def materialize(base, choice):
    """绝对倍数作用于原表，绝不在前次放缩后的表上叠乘。"""
    theta, codes = {}, {}
    for k, (level, code) in zip(SITES, choice, strict=True):
        t = base[k]
        theta[k] = (t * ALPHAS[level]).clamp_min(.001)
        codes[k] = torch.full_like(t, code, dtype=torch.int8)
    return theta, codes


def run(model, batch, theta, codes, original=False):
    if "y" in batch:
        raise ValueError("网络前向不能携带标签")
    # 03e 的 simulate 对所有非 A 方案执行相同的递推。只使用给定编码，不调用旧选档。
    z, layers = simulate(model, batch, theta, "A" if original else "M", codes, capture=True)
    if not torch.stack([torch.isfinite(v["voltage"]).all() for v in layers.values()]).all():
        raise ValueError("非有限末电位")
    return z, layers


def observed(entries):
    return {k: torch.stack(r["events"]).sum(0, dtype=torch.int16) for k, r in entries.items()}


def relative(z, y):
    return (z-y).square().sum()/y.square().sum()


def losses(z, ref, counts, theta, teacher):
    """平移和网络均用原工作精度，全图分子、分母在 float64 中归约。"""
    out, y = z.double(), ref.double()
    h = sum(relative(counts[k] * (theta[k].double()/4), teacher[k]) for k in SITES)/8
    scores = torch.stack((relative(out, y),
                          relative(out-out.mean(1, keepdim=True), y-y.mean(1, keepdim=True)), h))
    vals = scores.tolist()
    if not all(0 <= x < math.inf for x in vals):
        raise ValueError("教师能量为零或归一误差非有限")
    return dict(zip(METRICS, vals, strict=True))


def coordinate(arm, evaluate):
    """候选按固定次序访问。每处当前参数只用缓存的原结果，绝不重算后择优。"""
    target = TARGET[arm]
    chosen = ZERO
    best = evaluate(chosen)
    costs, moves = [best[0][target]], []
    for site in ORDER:
        if arm == "V" and site == 0:
            continue
        old = chosen
        for pair in grid(arm, site):
            if pair == old[site]:
                continue
            trial = old[:site] + (pair,) + old[site+1:]
            candidate = evaluate(trial)
            value = candidate[0][target]
            costs.append(value)
            if value < best[0][target]:
                chosen, best = trial, candidate
        moves.append([site, *chosen[site]])
    if len(costs) != BUDGET[arm] or not all(0 <= v < math.inf for v in costs):
        raise ValueError("搜索预算或目标值不符")
    scores, offset = best
    return dict(choice=chosen, offset=offset), dict(costs=costs, moves=moves, scores=scores)


def replay(arm, info):
    """仅从原目标序列重建各次胜出档，供公开复算。"""
    costs, moves, scores = info["costs"], info["moves"], info["scores"]
    if set(scores) != set(METRICS) or not all(
            type(v) in (float, int) and 0 <= v < math.inf for v in (*costs, *scores.values())):
        raise ValueError("校准误差缺项、非有限或为负")
    if arm == "A":
        if costs or moves:
            raise ValueError("A 禁止搜索")
        return ZERO
    if len(costs) != BUDGET[arm]:
        raise ValueError("前向次数不符")
    current = list(ZERO)
    price, cursor, history = costs[0], 1, []
    for site in ORDER:
        if arm == "V" and site == 0:
            continue
        old = current[site]
        choices = [old] + [p for p in grid(arm, site) if p != old]
        stop = cursor + len(choices) - 1
        prices = [price, *costs[cursor:stop]]
        price = min(prices)
        current[site] = choices[prices.index(price)]
        history.append([site, *current[site]])
        cursor = stop
    if history != moves or cursor != len(costs) or scores[TARGET[arm]] != price:
        raise ValueError("轨迹、最终目标或并列顺序不符")
    return tuple(current)


@torch.no_grad()
def calibrate(model, batch, base, *, log=None):
    if "y" in batch:
        raise ValueError("禁止带标签搜索")
    check_inputs(model, base)
    if any(float(v.min()) < .001 for v in base.values()):
        raise ValueError("旧阈值违反原始下限")
    device = batch.x.device
    start = clock(device)
    ref, hidden = trace(model, batch)
    teacher = {k: h.double() for k, h in hidden.items() if k in SITES}
    timings = dict(teacher_seconds=clock(device)-start, nodes=batch.num_nodes, arms={})
    plans = {}
    for arm in ARMS:
        def evaluate(choice):
            theta, codes = materialize(base, choice)
            z, entries = run(model, batch, theta, codes, arm == "A")
            offset = bias(ref, z)
            score = losses(z+offset, ref, observed(entries), theta, teacher)
            return score, offset

        before = clock(device)
        if arm == "A":
            scores, offset = evaluate(ZERO)
            plans[arm] = dict(choice=ZERO, offset=offset)
            info = dict(costs=[], moves=[], scores=scores)
        else:
            plans[arm], info = coordinate(arm, evaluate)
        info["seconds"] = clock(device)-before
        if replay(arm, info) != plans[arm]["choice"]:
            raise ValueError("无法从目标序列还原参数")
        timings["arms"][arm] = info
        if log:
            log(arm, len(info["costs"]), info["seconds"])
    return plans, timings
