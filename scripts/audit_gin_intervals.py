"""按 04f/04g 任务书独立复算区间。输入为归档 JSON，不导入原来的统计程序。"""
from itertools import product
from math import sqrt
from statistics import variance

import numpy as np
from scipy.stats import t

# 一行的组名依次是正、负、正、负项。最后两列为自身增益与失训检查。
F_CASES = [
    ("gin", "ad10 a s sd10", "ad10 a", ["ad10 a", "sd10 s"]),
    ("plus", "snodrop s a anodrop", "snodrop s", ["snodrop s", "anodrop a"]),
    None,  # 第三项只有隔离状态，保留校正分母与后续随机数流。
    ("gin", "acap a", "acap a", ["acap a"]),
    ("gin", "s rate", None, ["rate s"]),
    ("plus", "head s", "head s", ["head s"]),
]
G_CASES = [
    ("plus", "snorm s", None, ["snorm s"]),
    ("plus", "snorm s a anorm", "snorm s", ["snorm s", "anorm a"]),
    ("plus", "snorm a", None, ["snorm s"]),
    ("plus", "snorm anorm", None, ["snorm s", "anorm a"]),
]


def same(x, y):
    if np.shape(x) != np.shape(y):
        raise ValueError("复算不一致，维度不同")
    equal = x == y if x is None or y is None or isinstance(x, (str, dict)) else np.allclose(
        x, y, rtol=1e-11, atol=2e-9)
    if not equal:
        raise ValueError(f"复算不一致 {x} / {y}")


def resample(values, seed, tail):
    """独立写法。直接按编号索引取行求和，再用一维地址查图，排序后线性插值。"""
    rng = np.random.Generator(np.random.PCG64(seed))
    n, width = values.shape
    draws = 50_000
    distribution = np.empty(draws)
    # 128 是原抽样的随机调用粒度。改变粒度会改变取编号与取图的先后顺序。
    for i in range(0, draws, 128):
        size = min(128, draws-i)
        ids = rng.integers(n, size=(size, n))
        pics = rng.integers(width, size=(size, width), dtype=np.int32)
        rows = values[ids].sum(axis=1, dtype=np.int16)
        pics += np.arange(size, dtype=np.int32)[:, None]*width
        distribution[i:i+size] = rows.ravel()[pics].sum(axis=1)/(n*50)
    distribution.sort()
    return [np.interp([p, 1-p], np.linspace(0, 1, draws), distribution) for p in (.025, tail)]


def t_interval(center, parts, n, p):
    total = sum(parts)
    if not total:
        return [center, center]
    df = (n-1)/sum((a/total)**2 for a in parts)
    return center + np.array([-1, 1])*sqrt(total)*t.ppf(1-p, df)


def outer(counts, bound, signed, limits, p, n):
    box = []
    for name in signed:
        lo, hi = bound[name]
        y = counts[name]
        radius = sqrt(sum(max(abs(a-v), abs(b-v))**2 for a, b, v in zip(lo, hi, y, strict=True))/(n-1))/50
        sd = sqrt(variance(y.tolist()))/50
        box.append([max(0, sd-radius)**2/n, (sd+radius)**2/n])
    v = sum(high for _, high in box)
    corner = max((sum((x/sum(a))**2 for x in a) for a in product(*box) if sum(a)), default=1)
    return np.array(limits) + np.array([-1, 1])*sqrt(v)*t.ppf(1-p, (n-1)/corner)


def verdict(g, i, cut, low, gain, flags, welch, crossed):
    if g and flags:
        return "unclear"
    if low >= cut and min(welch[0], crossed[0]) > 0 and (gain is None or gain >= cut):
        return "supported" if g else "contribution" if i == 5 else "recovery"
    if g and max(welch[1], crossed[1]) < 0:
        return "behind"
    return "below" if not flags and max(welch[1], crossed[1]) < cut else "unclear"


def check_case(g, index, spec, rows, report):
    family, sequence, required, checks = spec
    terms = {k: (-1)**j for j, k in enumerate(sequence.split())}
    checked = [c.split() for c in checks]
    arms = set(terms).union(*checked)
    n = 6 if family == "gin" else 5
    cut = 1. if g and index > 2 else 1.448 if n == 5 else 1.940
    q = .025/(4 if g else 6)
    seed = (40500 if g else 40400)+index
    same(terms, report["weights"])
    same([cut, seed, 50000], [report["cut"], report["seed"], report["draws"]])
    groups = {k: [rows[family, k, s] for s in range(801, 801+n)] for k in arms}
    counts = {k: np.array([item[0] for item in r]) for k, r in groups.items()}
    train = {k: sum(item[1] for item in r) for k, r in groups.items()}
    hits = {k: np.stack([item[2][0] for item in r]) for k, r in groups.items()}
    edges = {k: [np.stack([fn(item[2], axis=0) for item in r]) for fn in (np.min, np.max)]
             for k, r in groups.items()}
    values = sum(sign*hits[k] for k, sign in terms.items())
    y = sum(sign*counts[k] for k, sign in terms.items())
    delta = int(y.sum())/(n*50)
    same(delta, report["delta"])
    same(values.mean()*100, report["first_probe_delta"])
    crossed = resample(values, seed, q)
    parts = [variance(counts[k].tolist())/(2500*n) for k in terms]
    for j, (label, p) in enumerate((("nominal", .025), ("adjusted", q))):
        same(t_interval(delta, parts, n, p), report["welch"][label])
        same(t_interval(delta, [variance(y.tolist())/(2500*n)], n, p), report["paired"][label])
        same(crossed[j], report["crossed"][label])

    def linear(bands, j):
        return sum(w*bands[k][j if w > 0 else 1-j] for k, w in terms.items())

    results = []
    for test in ("initial", "uniform", "envelope"):
        if test == "envelope":
            bound = {k: (a.sum(1), b.sum(1)) for k, (a, b) in edges.items()}
        else:
            m = int(test == "uniform")
            bound = {k: (v-m, v+m) for k, v in counts.items()}
        limits = [int(linear(bound, j).sum())/(50*n) for j in (0, 1)]

        def lower(x, y, bands=bound):
            return int((bands[x][0]-bands[y][1]).sum())/(50*n)

        gain = lower(*required.split()) if required else None
        flags = sorted(a for a, b in checked if lower(a, b) <= -1 and train[b]-train[a] >= 5*450*n)
        if test == "initial":
            data = report
            w, b = t_interval(delta, parts, n, q), crossed[1]
            expected = data["initial_verdict"]
        else:
            data = report["sensitivity"][test]
            same(limits, data["range"])
            w = outer(counts, bound, terms, limits, q, n)
            if test == "uniform":
                b = crossed[1] + np.array([-1, 1])*len(terms)/50
            else:
                b = []
                for j in (0, 1):
                    alternative = linear(edges, j)
                    margins = crossed if np.array_equal(alternative, values) else resample(alternative, seed, q)
                    b.append(margins[1][j])
            same(w, data["welch"])
            same(b, data["crossed"])
            expected = data["verdict"]
        same(gain, data["gain"])
        same(" ".join(flags), " ".join(sorted(data["flagged"])))
        result = verdict(g, index, cut, limits[0], gain, flags, w, b)
        same(result, expected)
        results.append(result)
    final = results[0] if len(set(results)) == 1 else "unclear"
    if g and set(results) == {"below", "behind"}:
        final = "below"
    same(final, report["verdict"])
    return dict(delta=delta, verdict=final, seed=seed)


def verify(g, rows, summary):
    verified = []
    specs = G_CASES if g else F_CASES
    for i, (spec, report) in enumerate(zip(specs, summary["tests"], strict=True), 1):
        if spec is None:
            same(report["verdict"], "quarantined")
            same(report["initial_verdict"], "quarantined")
            same(report["cut"], 1.94)
            same(" ".join(report["failed"]), "gin-spost-s801-T8")
            if {"delta", "crossed", "welch", "paired", "gain", "sensitivity", "first_probe_delta"} & report.keys():
                raise ValueError("隔离项仍含主统计量")
            verified.append(dict(verdict="quarantined"))
        else:
            verified.append(check_case(g, i, spec, rows, report))
    if g:
        leads = {x["verdict"] for x in verified[2:]}
        goal = "both" if leads == {"supported"} else "excluded" if leads & {"behind", "below"} else "unclear"
        same(goal, summary["goal"])
    return verified
