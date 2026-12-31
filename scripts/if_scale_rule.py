"""04n 先均分八批再取八种子中位数，定尺只许用预定的首个有效锚。"""
from collections import defaultdict
import math
from statistics import fmean, median

from gin_noise import require
from if_scale_data import ANCHOR, AT, FAMILIES, GRID, SEEDS
from if_scale_probe import divisors


def means(job, result):
    by_group = defaultdict(dict)
    fields = result["rows"][0]["fields"].keys()
    for row in result["rows"]:
        group = by_group[row["stage"], row["d"]]
        require(row["batch"] not in group and row["fields"].keys() == fields
                and all(math.isfinite(x) for x in row["fields"].values()), "重复、缺项或非有限值")
        group[row["batch"]] = row["fields"]
    expected = {(k, d) for k in (AT if job.steps else (0,)) for d in divisors(job)}
    require(set(by_group) == expected and all(set(g) == set(range(129, 137))
            for g in by_group.values()), "测量不完整")
    curves = result["warm"]
    require(set(curves) == ({"1.0", "100.0"} if job.steps else set())
            and all(len(v) == 128 and all(set(p) == {"loss", "sigma", "sigma_c"}
                    and all(math.isfinite(x) for x in p.values()) for p in v)
                    for v in curves.values()), "暖身不完整")
    return {key: {k: fmean(t[k] for t in group.values()) for k in fields}
            for key, group in by_group.items()}


def degenerate(m):
    return (m["sigma_c"] <= 1e-7 or m["D_c"] <= 1e-7
            or m["nonzero"] < .0001 or m["coverage"] < .5)


def choose(target, values):
    require(set(values) == set(GRID) and all(math.isfinite(v) and v >= 0
            for v in [target, *values.values()]), "候选不全或非法尺度")
    choices = [(abs(math.log2(x)-math.log2(target)), abs(math.log2(d)), d)
               for d, x in values.items() if x > 0 and target > 0]
    return min(choices)[2] if choices else None


def decide(stats):
    eligibility = {}
    pick = None
    for stage in AT:
        invalid = [f for f in FAMILIES if degenerate(stats[f, stage, ANCHOR[f]])]
        eligibility[str(stage)] = invalid
        if not invalid and pick is None:
            pick = stage
    reasons, matches = [], {}
    if pick is None:
        reasons.append("all_degenerate")
    else:
        for key in ("sigma_c", "D_c", "sigma", "D"):
            target = stats["gin", pick, ANCHOR["gin"]][key]
            d = choose(target, {d: stats["gcn", pick, d][key] for d in GRID})
            matches[key] = d
            if d is None:
                reasons.append("missing_"+key)
            elif d in (min(GRID), max(GRID)):
                reasons.append("endpoint_"+key)
        for key in ("sigma", "D"):
            a, b = matches[key], matches[key+"_c"]
            if a and b and abs(math.log2(a/b)) >= 2:
                reasons.append("sensitive_"+key)
    distinct = sorted({matches[k] for k in ("sigma_c", "D_c")} - {1.}) if not reasons else []
    return dict(degenerate=eligibility, stage=pick, matches=matches, stop=reasons,
                proposed_divisors=distinct)


def aggregate(rows):
    """输入键为 (架构, s/a, 锚点, d)，每组再按种子编号索引。"""
    stats, summary = {}, []
    for (family, kind, stage, d), by_seed in sorted(rows.items()):
        require(set(by_seed) == set(SEEDS), "缺失种子")
        keys = by_seed[SEEDS[0]].keys()
        require(all(m.keys() == keys for m in by_seed.values()), "种子字段变化")
        med = {k: median(m[k] for m in by_seed.values()) for k in sorted(keys)}
        entry = dict(family=family, kind=kind, stage=stage, d=d, median=med)
        if kind == "s":
            stats[family, stage, d] = med
            if d == ANCHOR[family]:
                entry["degenerate_seeds"] = [s for s, v in by_seed.items() if degenerate(v)]
        summary.append(entry)
    return dict(decision=decide(stats), measurements=summary)
