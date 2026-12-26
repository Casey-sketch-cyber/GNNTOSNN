"""04f 的预注册对比。每个输入由同一骨架的编号 × 验证图组成。"""
import itertools
import math

import numpy as np
from scipy.stats import t

# 标识、骨架、线性对比、落后方变化、疑似失训检查的同侧配对。
PRIMARY = (
    ("drop", "gin", {"ad10": 1, "a": -1, "sd10": -1, "s": 1},
     ("ad10", "a"), (("ad10", "a"), ("sd10", "s"))),
    ("nodrop", "plus", {"snodrop": 1, "s": -1, "anodrop": -1, "a": 1},
     ("snodrop", "s"), (("snodrop", "s"), ("anodrop", "a"))),
    ("post", "gin", {"apost": 1, "a": -1, "spost": -1, "s": 1},
     ("apost", "a"), (("apost", "a"), ("spost", "s"))),
    ("cap", "gin", {"acap": 1, "a": -1}, ("acap", "a"), (("acap", "a"),)),
    ("transmit", "gin", {"s": 1, "rate": -1}, None, (("rate", "s"),)),
    ("head", "plus", {"head": 1, "s": -1}, ("head", "s"), (("head", "s"),)),
)
CUT = {"gin": 1.940, "plus": 1.448}
DRAWS = 50_000
TAILS = {"nominal": .025, "adjusted": .025/len(PRIMARY)}


def limits(delta, variance, df, tails=TAILS):
    result = {}
    for label, tail in tails.items():
        half = float(t.isf(tail, df)*math.sqrt(variance)) if variance else 0.
        result[label] = [delta-half, delta+half]
    return result


def analytic(delta, scores, weights, tails=TAILS):
    parts = [(scores[k].var(ddof=1) * w*w / len(scores[k]), len(scores[k])-1)
             for k, w in weights.items()]
    total = sum(v for v, _ in parts)
    df = total**2 / sum(v*v/n for v, n in parts) if total else math.inf
    paired = sum(scores[k] * w for k, w in weights.items())
    return (limits(delta, total, df, tails),
            limits(delta, paired.var(ddof=1)/len(paired), len(paired)-1, tails))


def paired_cross(values, seed, draws=DRAWS, tails=TAILS):
    """同编号、同图先取线性组合，再将两个维度分别有放回重采样。"""
    n, m = values.shape
    rng = np.random.Generator(np.random.PCG64(seed))
    estimates = np.empty(draws)
    for first in range(0, draws, 128):
        size = min(128, draws-first)
        ids = rng.integers(0, n, (size, n))
        rows = np.bincount((ids + n*np.arange(size)[:, None]).ravel(),
                           minlength=size*n).reshape(size, n)
        sums = rows.astype(np.int16) @ values
        cols = rng.integers(0, m, (size, m), dtype=np.int32)
        estimates[first:first+size] = np.take_along_axis(sums, cols, 1).sum(axis=1) * (100/(n*m))
    return {k: np.quantile(estimates, [p, 1-p], method="linear").tolist() for k, p in tails.items()}


def decide(effect, gain, cut, intervals, impaired):
    if (effect >= cut and all(lo > 0 for lo, _ in intervals)
            and (gain is None or gain >= cut)):
        return "contribution" if gain is None else "recovery"
    if not impaired and all(hi < cut for _, hi in intervals):
        return "below"
    return "unclear"


def welch_outer(counts, bounds, weights, endpoints, tails=TAILS):
    """中心移动和每组标准差的扰动分开包住，df 在方差贡献盒子的角点取下界。"""
    n = len(next(iter(counts.values())))
    box = []
    for k, weight in weights.items():
        d = np.maximum(counts[k]-bounds[k][0], bounds[k][1]-counts[k])/50
        radius = np.linalg.norm(d) / math.sqrt(n-1)
        sd = counts[k].std(ddof=1)/50
        box.append([(weight*value)**2/n for value in (max(0., sd-radius), sd+radius)])
    # 固定其余 v_i 时，(Σv)^2 / Σv² 随单个 v 先升后降，最小值在端点。
    df = min(((n-1)*sum(v)**2/sum(x*x for x in v)
              for v in itertools.product(*box) if sum(v) > 0), default=math.inf)
    var = sum(hi for _, hi in box)
    half = limits(0., var, df, tails)["adjusted"][1]
    return [float(endpoints[0]-half), float(endpoints[1]+half)]


def extrema(bounds, coefficients):
    n = len(next(iter(bounds.values()))[0])
    return [sum(w*int(bounds[k][i if w > 0 else 1-i].sum())
                for k, w in coefficients.items())/(50*n) for i in (0, 1)]


def evaluate(index, hits, train_counts, draws=DRAWS, *, official=None, envelope=None):
    spec = PRIMARY[index-1]
    return contrast_test(index, spec, hits, train_counts, draws=draws, official=official,
                         envelope=envelope, cut=CUT[spec[1]], tails=TAILS, seed=40400+index,
                         policy=decide)


def contrast_test(index, spec, hits, train_counts, *, draws, official, envelope, cut, tails, seed, policy):
    """两套试验各用自己的对比、门槛、校正、随机数流和判定。数值保护一致。"""
    key, family, weights, gain_pair, checks = spec
    n = 6 if family == "gin" else 5
    counts, bands = {}, {}
    for name in weights:
        x = hits[name]
        if (x.shape != (n, 5000) or not np.isin(x, [0, 1]).all() or len(train_counts[name]) != n
                or not all(0 <= c <= 45000 for c in train_counts[name])):
            raise ValueError("缺失或错误的配对样本")
        raw = x.sum(axis=1).astype(np.int64)
        counts[name] = np.asarray(official[name]) if official is not None else raw
        lo, hi = envelope[name] if envelope is not None else (x, x)
        v = counts[name]
        if (v.shape != (n,) or not np.issubdtype(v.dtype, np.integer) or np.any(abs(v-raw) > 1)
                or lo.shape != x.shape or hi.shape != x.shape or np.any(lo > x) or np.any(hi < x)
                or not np.isin(lo, [0, 1]).all() or not np.isin(hi, [0, 1]).all()
                or np.any(lo.sum(axis=1) > v) or np.any(hi.sum(axis=1) < v)):
            raise ValueError("首次位图、包络与训练记录不符")
        bands[name] = (lo, hi)
    scores = {k: counts[k]/50 for k in weights}
    delta = sum(w*int(counts[k].sum()) for k, w in weights.items())/(50*n)
    contrast = sum(w*hits[k].astype(np.int16) for k, w in weights.items())
    welch, paired = analytic(delta, scores, weights, tails)
    cross = paired_cross(contrast, seed, draws, tails)

    def assess(bounds, w_ci, b_ci):
        effect = extrema(bounds, weights)
        gain = extrema(bounds, {gain_pair[0]: 1, gain_pair[1]: -1})[0] if gain_pair else None
        flagged = [a for a, b in checks if
                   int(sum(train_counts[b])) - int(sum(train_counts[a])) >= 5*450*n
                   and extrema(bounds, {a: 1, b: -1})[0] <= -1]
        verdict = policy(effect[0], gain, cut, (w_ci, b_ci), flagged)
        return dict(range=effect, gain=gain, flagged=flagged, verdict=verdict,
                    welch=w_ci, crossed=b_ci)

    raw = assess({k: (v, v) for k, v in counts.items()}, welch["adjusted"], cross["adjusted"])
    uniform = {k: (v-1, v+1) for k, v in counts.items()}
    pad = sum(abs(w) for w in weights.values())/50
    checks_out = {"uniform": assess(
        uniform, welch_outer(counts, uniform, weights, extrema(uniform, weights), tails),
        [cross["adjusted"][0]-pad, cross["adjusted"][1]+pad])}
    edge_counts = {k: tuple(x.sum(axis=1).astype(np.int64) for x in bound)
                   for k, bound in bands.items()}
    outer = []
    for i in (0, 1):
        z = sum(w*bands[k][i if w > 0 else 1-i].astype(np.int16) for k, w in weights.items())
        edge = cross if np.array_equal(z, contrast) else paired_cross(z, seed, draws, tails)
        outer.append(edge["adjusted"][i])
    checks_out["envelope"] = assess(
        edge_counts, welch_outer(counts, edge_counts, weights, extrema(edge_counts, weights), tails), outer)
    verdict = raw["verdict"]
    if any(v["verdict"] != verdict for v in checks_out.values()):
        verdict = "unclear"
    return dict(index=index, key=key, family=family, weights=weights, delta=delta,
                first_probe_delta=int(contrast.sum())/(50*n), gain=raw["gain"], cut=cut,
                welch=welch, paired=paired, crossed=cross, flagged=raw["flagged"], verdict=verdict,
                initial_verdict=raw["verdict"], sensitivity=checks_out, seed=seed, draws=draws)
