"""04o 封存后统计。输入均为相同编号和图序上的正确计数、位图、活动量。"""
import numpy as np

from gin_dose_stats import policy
from gin_mech_stats import DRAWS, analytic, extrema, paired_cross, welch_outer
from gin_noise import require
from readout_model import BASE, MAIN, SEARCH, SMALL
from readout_ridge import LINEAR, NEIGHBOR

TAILS = {"nominal": .025, "adjusted": .025/3}
SIZES = {"r": 30000, "v": 5000, "w": 5000}
FORMAL = (("readout", "IL0", "IO0"), ("relu", "IL*", "RO*"), ("relu", "IL*", "RL*"),
          ("synchrony", "T", "B"), ("synchrony", "T", "P"))
# 各项只作说明，统一用前八个编号。四项之和是在同一张图、同一编号上先作差。
DESCRIPTIVE = (
    ("ID0", "IO0"), ("IH0", "IO0"), ("IL0", "IH0"), ("IL0", "ID0"),
    ("RL0", "RO0"), ("ZL0", "ZO0"), ("IL0", "IO0", "RL0", "RO0"),
    ("IL0", "IO0", "ZL0", "ZO0"), ("IO0", "RO0"), ("IL0", "RL0"),
    ("IO0", "ZO0"), ("IL0", "ZL0"), ("IL*", "ZO*"), ("IL*", "ZL*"),
    ("RL*", "RO*"), ("ZL*", "ZO*"), ("IL*", "IL0"), ("RO*", "RO0"),
    ("RL*", "RL0"), ("ZO*", "ZO0"), ("ZL*", "ZL0"), ("P", "B"),
    ("B", "IO0"), ("T", "IO0"), ("separate", "sum"), ("sum", "IO0"),
    ("sum", "branches"), ("B", "separate"))


def check_input(groups, counts, hits):
    tags = set(BASE) | {t+"*" for t in SEARCH} | set(LINEAR+NEIGHBOR)
    n = len(groups["IO0"])
    require(n in (8, 16) and set(groups) == set(counts) == set(hits) == tags, "组别缺漏")
    for k, identities in groups.items():
        m = n if k in MAIN+LINEAR+NEIGHBOR else 8
        require(len(set(identities)) == len(identities) == m and hits[k].shape == (m, 5000)
                and np.isin(hits[k], [0, 1]).all() and set(counts[k]) == set(SIZES)
                and np.array_equal(hits[k].sum(axis=1), counts[k]["w"]), "编号或位图不符")
        for part, size in SIZES.items():
            v = counts[k][part]
            require(v.shape == (m,) and v.dtype.kind == "i" and 0 <= v.min() <= v.max() <= size,
                    "正确数类型或范围错误")
    for k in SEARCH:
        a, b = k+"*", k+"0"
        if groups[a][:8] == groups[b][:8]:
            require(np.array_equal(hits[a][:8], hits[b][:8]) and all(
                np.array_equal(counts[a][p][:8], counts[b][p][:8]) for p in SIZES), "同配方别名不符")
    return n


def condition(target, ref, counts, radius):
    a, b = counts[target], counts[ref]
    n = min(len(a["r"]), len(b["r"]))
    drop = {k: int((b[k][:n]-a[k][:n]).sum()) for k in SIZES}
    # 实际计数保留整型，避免 5.00、1.00 两个边界因四舍五入改变。
    absolute_n = len(a["r"])
    low = int(a["r"].sum()) <= 6000*absolute_n
    v = drop["v"] >= 50*n
    w = drop["w"]+(2*radius*n if target != ref else 0) >= 50*n
    impaired = low or (drop["r"] >= 1500*n and (v or w))
    return dict(ref=ref, n=n, absolute_n=absolute_n, drop=drop, low=low, flags=impaired, radius=radius)


def failure_flags(groups, counts, radius):
    outcome = {k: condition(k, k[0]+"O0", counts, radius) for k in BASE}
    for tag in SEARCH:
        key, fixed = tag+"*", tag+"0"
        row = condition(key, fixed, counts, radius)
        if groups[key][:8] == groups[fixed][:8]:
            row.update(inherited=fixed, flags=row["flags"] or outcome[fixed]["flags"])
        outcome[key] = row
    for key in NEIGHBOR:
        outcome[key] = condition(key, "B", counts, radius)
    return outcome


def exchange(measured, n):
    require(len(measured) == n, "缺少同拍活动量")
    rows = np.array([s["edge_counts"] for s in measured], dtype=np.int64)
    rms = np.array([s["rms"] for s in measured], dtype=float)
    require(rows.shape == (n, 4, 5) and rms.shape == (n, 4, 3)
            and np.all(rows >= 0) and np.all(rows[:, :, 0] > 0)
            and np.all(rows[:, :, 0] >= rows[:, :, 1])
            and np.all(rows[:, :, 1:2] >= rows[:, :, 2:]) and np.isfinite(rms).all(),
            "活动量维度或边界错误")
    result = []
    for layer in range(4):
        a = rows[:, layer]
        active = a[:, 1] > 0
        total, events = a[:, 0], a[:, 1]
        changes = {}
        for index, label in enumerate(("count", "degree", "voltage")):
            y = a[:, 2+index]
            fractions = [int(i)/int(j) if j else None for i, j in zip(y, events, strict=True)]
            denom = np.flatnonzero(active)
            median = float(np.median(y[denom]/events[denom])) if len(denom) else None
            changes[label] = dict(changed=y.tolist(), fraction=fractions, median=median,
                                  all_fraction=(y/total).tolist(),
                                  all_weighted=float(y.sum()/total.sum()),
                                  rms=rms[:, layer, index].tolist(),
                                  rms_mean=float(rms[:, layer, index].mean()))
        # 偶数编号的中位数恰好 20% 时用有理数比较，避免浮点误差。
        passes = False
        if active.all():
            from fractions import Fraction
            v = sorted(Fraction(int(k), int(d)) for k, d in zip(a[:, 2], events, strict=True))
            passes = v[n//2-1]+v[n//2] >= Fraction(2, 5)
        result.append(dict(layer=layer+1, total=total.tolist(), active=events.tolist(),
                           all_nonzero=bool(active.all()), active_fraction=(events/total).tolist(),
                           active_weighted=float(events.sum()/total.sum()), changes=changes,
                           threshold_met=passes))
    return dict(identified=all(v["threshold_met"] for v in result[1:]), layers=result)


def weights_for(labels, groups, n):
    reps, weights = {}, {}
    for k, sign in zip(labels, (1, -1, -1, 1)[:len(labels)], strict=True):
        name = reps.setdefault(tuple(groups[k][:n]), k)
        weights[name] = weights.get(name, 0)+sign
    return {k: v for k, v in weights.items() if v}


def contrast(test, labels, groups, hits, flags, sensitive, changed, index, draws):
    primary = index < len(FORMAL)
    n = len(groups["IO0"]) if primary else len(SMALL)
    weights = weights_for(labels, groups, n)
    seed = 47101+index
    record = dict(test=test, labels=list(labels), primary=primary, n=n, weights=weights, seed=seed)
    if not weights:
        require(not primary, "主项别名错误")
        return dict(**record, shared=True, delta=0., paired_delta=[0.]*n, draws=0,
                    welch={"nominal": [0., 0.]}, crossed={"nominal": [0., 0.]})
    counts = {k: hits[k][:n].sum(axis=1, dtype=np.int64) for k in weights}
    values = sum(w*hits[k][:n].astype(np.int16) for k, w in weights.items())
    delta = int(values.sum())/(50*n)
    tails = TAILS if primary else {"nominal": .025}
    w, _ = analytic(delta, {k: v/50 for k, v in counts.items()}, weights, tails)
    c = paired_cross(values, seed, draws, tails)
    record.update(delta=delta, paired_delta=(values.sum(1)/50).tolist(), welch=w,
                  crossed=c, draws=draws, shared=False)
    if not primary:
        return record
    bounds = {k: (v-1, v+1) for k, v in counts.items()}
    points = extrema(bounds, weights)
    outer = welch_outer(counts, bounds, weights, points, tails)
    margin = sum(abs(x) for x in weights.values())*.02
    extended = [c["adjusted"][0]-margin, c["adjusted"][1]+margin]
    involved = set(labels) | ({"IO0", "B"} if test == "synchrony" else set())
    detected = sorted(k for k in involved if flags[k]["flags"])
    possible = sorted(k for k in involved if sensitive[k]["flags"])
    raw = policy([delta, delta], w["adjusted"], c["adjusted"], detected)
    robust = policy(points, outer, extended, possible)
    insufficient = test == "synchrony" and not changed
    record.update(raw=raw, impaired=detected, exchange_failed=insufficient,
                  sensitivity=dict(points=points, welch=outer, crossed=extended,
                                   impaired=possible, verdict=robust),
                  verdict=raw if raw == robust and not insufficient else "未定")
    return record


def calculate(groups, counts, hits, measured, draws=DRAWS):
    n = check_input(groups, counts, hits)
    activities = exchange(measured, n)
    flags = failure_flags(groups, counts, 0)
    sensitive = failure_flags(groups, counts, 1)

    def run(t, labels, i):
        return contrast(t, labels, groups, hits, flags, sensitive, activities["identified"], i, draws)

    tests = [run(t, (a, b), i) for i, (t, a, b) in enumerate(FORMAL)]
    gates = {}
    for name in ("readout", "relu", "synchrony"):
        verdicts = [r["verdict"] for r in tests if r["test"] == name]
        gates[name] = dict(components=verdicts, passed=all(v == "左侧领先" for v in verdicts))
    other = [run("descriptive", labels, len(FORMAL)+i) for i, labels in enumerate(DESCRIPTIVE)]
    return dict(flags=flags, sensitive=sensitive, exchange=activities, tests=tests, gates=gates,
                descriptive=other, n=n, tails=TAILS, draws=draws)
