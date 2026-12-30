"""冻结后的统计。唯一逐图输入为匿名的 0/1 正确指示，先在同一模型内判整对。"""
from __future__ import annotations

from itertools import product
import math
import statistics

import numpy as np
from scipy.stats import t as student

from .common import ALL, NEURAL, RIVALS, SPLITS, TASKS, check

SIZES = ("small", "full")
GINS = ("gin0", "gineps")


def cell_key(task, size, split):
    return f"{task}/{size}/{split}"


def treatment(task, size, split, alg):
    return f"{cell_key(task, size, split)}/{alg}"


def spread(vals):
    seq = [float(x) for x in vals]
    return {"mean": statistics.mean(seq), "sd": statistics.stdev(seq) if len(seq) > 1 else None,
            "min": min(seq), "max": max(seq)}


def pack(task, size, alg, hits):
    # 原始形状为包数 × 每包实际模型数 × 图对数 × 正负两张图。
    small = size == "small"
    nb = 8 if small else 1
    ns = (2 if small else 5) if alg in NEURAL else 1
    data = np.asarray(hits)
    check(data.shape == (nb, ns, 256, 2) and data.dtype.kind in "iu" and
          np.all((data == 0) | (data == 1)), "invalid hit block")
    strata = 8 if task in ("M", "R") else 2
    single = data.mean(axis=-1)
    paired = data.min(axis=-1)
    check(np.array_equal(paired, data.prod(axis=-1)), "pair correctness")
    def desc(g):
        values = g.mean(axis=-1)
        return dict(mean=float(g.mean()), model_values=values.tolist(),
                    between_draws=spread(values.mean(axis=1)) if small else None,
                    within_draws=[spread(v) for v in values] if ns > 1 else None,
                    by_variant=g.reshape(nb, ns, strata, -1).mean(axis=(0, 1, 3)).tolist())
    entry = dict(accuracy=desc(single), pair=desc(paired),
                 both_wrong=float((single == 0).mean()), one_right=float((single == .5).mean()),
                 draws=nb, models_per_draw=ns)
    if small:
        matrix = single.mean(axis=1)
    else:
        # 重复仅为了对齐同一行，描述统计与模型计数只认原始一份。
        matrix = np.broadcast_to(single[0], (5, 256))
    check(entry["accuracy"]["mean"] == float(matrix.mean()), "equal-weight pooling")
    return entry, matrix


def contrast(x, y, k):
    delta = x-y
    n = len(x)
    check(x.shape == y.shape == (n, 256) and n in (5, 8) and k in (2, 8), "paired rows")
    diffs = delta.mean(axis=1)
    cols = delta.mean(axis=0).reshape(k, -1)
    u = float(diffs.var(ddof=1))/n if np.ptp(diffs) > 0 else 0.
    v = sum(float(s.var(ddof=1)) for s in cols if np.ptp(s) > 0)/(k*k*cols.shape[1])
    se = max(math.sqrt(u+v), 1/512)
    df = (u+v)**2/(u**2/(n-1)+v**2/(256-k)) if u+v else float(n-1)
    a = float(delta.mean())
    half = float(student.ppf(.975, df))*se
    out = dict(gap=a, by_row=diffs.tolist(), by_variant=cols.mean(axis=1).tolist(),
               U=u, V=v, se=se, df=df, lower=a-half, upper=a+half,
               one_sided_p=float(student.sf(a/se, df)))
    check(math.isfinite(half) and 0 <= out["one_sided_p"] <= 1, "nonfinite contrast")
    return out


def holm(raw):
    corrected = {}
    high = 0.
    for i, key in enumerate(sorted(raw, key=raw.get)):
        check(0. <= raw[key] <= 1., "bad p-value")
        high = max(high, raw[key]*(len(raw)-i))
        corrected[key] = min(1., high)
    return corrected


def evaluate(tags, flags):
    """tags 每次按任务和一种留出返回一组模型结果。flags 在揭盲前冻结。"""
    table = {}
    claims = {}
    raw = {}
    for task, split in product(TASKS, SPLITS):
        data = tags(task, split)
        for size in SIZES:
            cell = cell_key(task, size, split)
            stats, mat = {}, {}
            for alg in ALL:
                stats[alg], mat[alg] = pack(task, size, alg, data[size][alg])
                stats[alg]["limited"] = flags[task][size][alg]["limited"]
            rank = sorted(ALL, key=lambda a: -stats[a]["accuracy"]["mean"])
            def accuracy(alg):
                return stats[alg]["accuracy"]["mean"]
            for alg in ALL:
                stats[alg]["rank"] = 1 + sum(accuracy(h) > accuracy(alg) for h in ALL)
            k = 8 if task in ("M", "R") else 2
            table[cell] = dict(results=stats, order=rank,
                               first=[a for a in rank if stats[a]["rank"] == 1],
                               at_least_99=[a for a in rank if accuracy(a) >= .99],
                               gin0_minus_gineps=contrast(mat["gin0"], mat["gineps"], k))
            for gin in GINS:
                key = treatment(task, size, split, gin)
                comparisons = {}
                for ref in RIVALS:
                    delta = contrast(mat[gin], mat[ref], k)
                    delta["pair_gap"] = stats[gin]["pair"]["mean"]-stats[ref]["pair"]["mean"]
                    comparisons[ref] = delta
                raw[key] = max(c["one_sided_p"] for c in comparisons.values())
                claims[key] = dict(comparisons=comparisons, intersection_p=raw[key],
                                   min_gap=min(c["gap"] for c in comparisons.values()),
                                   min_pair_gap=min(c["pair_gap"] for c in comparisons.values()),
                                   min_low=min(c["lower"] for c in comparisons.values()),
                                   restricted=[a for a in (gin, *RIVALS) if stats[a]["limited"]],
                                   ranked_first=stats[gin]["rank"] == 1)
    check(len(table) == 16 and len(claims) == 32, "coverage")
    adjusted = holm(raw)
    for key, claim in claims.items():
        claim["holm_p"] = adjusted[key]
        gates = dict(margin=claim["min_gap"] >= .02, whole_pair=claim["min_pair_gap"] > 0,
                     intervals=claim["min_low"] > 0., holm=adjusted[key] <= .05,
                     unrestricted=not claim["restricted"])
        claim["failed"] = [name for name, ok in gates.items() if not ok]
        claim["passes"] = all(gates.values())
    return {"cells": table, "claims": claims, "passed": sorted(k for k in claims if claims[k]["passes"])}
