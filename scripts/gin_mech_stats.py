"""04f 的预注册对比。每个输入由同一骨架的编号 × 验证图组成。"""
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


def limits(delta, variance, df):
    result = {}
    for label, tail in TAILS.items():
        half = float(t.isf(tail, df)*math.sqrt(variance)) if variance else 0.
        result[label] = [delta-half, delta+half]
    return result


def analytic(delta, scores, weights):
    parts = [(scores[k].var(ddof=1) * w*w / len(scores[k]), len(scores[k])-1)
             for k, w in weights.items()]
    total = sum(v for v, _ in parts)
    df = total**2 / sum(v*v/n for v, n in parts) if total else math.inf
    paired = sum(scores[k] * w for k, w in weights.items())
    return (limits(delta, total, df),
            limits(delta, paired.var(ddof=1)/len(paired), len(paired)-1))


def paired_cross(values, seed, draws=DRAWS):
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
    return {k: np.quantile(estimates, [p, 1-p], method="linear").tolist() for k, p in TAILS.items()}


def decide(effect, gain, cut, intervals, impaired):
    if (effect >= cut and all(lo > 0 for lo, _ in intervals)
            and (gain is None or gain >= cut)):
        return "contribution" if gain is None else "recovery"
    if not impaired and all(hi < cut for _, hi in intervals):
        return "below"
    return "unclear"


def evaluate(index, hits, train_counts, draws=DRAWS):
    key, family, weights, gain_pair, checks = PRIMARY[index-1]
    n = 6 if family == "gin" else 5
    for name in weights:
        if (hits[name].shape != (n, 5000) or not np.isin(hits[name], [0, 1]).all()
                or len(train_counts[name]) != n
                or not all(0 <= c <= 45000 for c in train_counts[name])):
            raise ValueError("缺失或错误的配对样本")
    scores = {k: hits[k].sum(axis=1)/50 for k in weights}
    contrast = sum(w * hits[k].astype(np.int16) for k, w in weights.items())
    delta = int(contrast.sum())/(50*n)
    seed = 40400 + index
    welch, paired = analytic(delta, scores, weights)
    cross = paired_cross(contrast, seed, draws)

    def change(left, right):
        return (int(hits[left].sum()) - int(hits[right].sum()))/(50*n)

    gain = change(*gain_pair) if gain_pair else None
    flagged = [a for a, b in checks if
               int(sum(train_counts[b])) - int(sum(train_counts[a])) >= 5*450*n
               and change(a, b) <= -1]
    intervals = (welch["adjusted"], cross["adjusted"])
    return dict(index=index, key=key, family=family, weights=weights, delta=delta,
                gain=gain, cut=CUT[family], welch=welch, paired=paired, crossed=cross,
                flagged=flagged, verdict=decide(delta, gain, CUT[family], intervals, flagged),
                seed=seed, draws=draws)
