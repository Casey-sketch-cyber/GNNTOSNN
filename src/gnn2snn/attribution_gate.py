"""任务 03a 登记版的验证范围和判定。只读未舍入的逐次记录。"""

import math
from collections import defaultdict
from statistics import mean

DATASETS = ("mnist-sp", "cifar10-sp")
SEEDS = (41, 95, 12, 35)
SETS = {
    "original": tuple(f"{d}/gin" for d in DATASETS),
    "specified": tuple(f"{d}/s{s}" for d in DATASETS for s in (2, 4)),
    "mlp": tuple(f"{d}/mlp" for d in DATASETS),
}
C2_CASES = (("gin", 41), ("gin", 12), ("gin_plus", 3))
READINGS = ("concentration", "masking", "upstream")
GROUPS = ("channel", "degree", "random")


def requested(cell, enabled=None):
    """调试时启用三项。验证时只取通过项的并集。"""
    debug = enabled is None
    if debug:
        enabled = READINGS
    ch = ("channel",)
    if cell in SETS["mlp"]:
        return {"A": GROUPS, "Q": GROUPS} if "masking" in enabled else {}
    if cell not in SETS["original"] + SETS["specified"]:
        raise ValueError(cell)
    if debug:
        return {**dict.fromkeys("ABCQ", GROUPS), "L": ch}
    result = {}
    if "concentration" in enabled:
        result.update(dict.fromkeys("ABCQ", ch))
    if "masking" in enabled:
        result.update(dict.fromkeys("ABQ", GROUPS))
    if "upstream" in enabled and cell in SETS["original"]:
        result["L"] = ch
        result.setdefault("A", ch)
    return result


def enabled_by(verdicts):
    return tuple(k for k, v in verdicts.items() if v is True)


def ratio(a, b):
    return a / b if a is not None and b else None


def gain(a, b):
    return 1 - a / b if b else None


def average(values):
    x = list(values)
    return None if not x or None in x else mean(x)


def mean_fields(rows):
    keys = rows[0].keys()
    if any(r.keys() != keys for r in rows):
        raise ValueError("字段不齐")
    return {k: average(r[k] for r in rows) for k in keys}


def flatten(row, modes):
    flat = {}
    if set(row) != set(modes):
        raise ValueError("干预集合不符")
    for mode, groups in modes.items():
        if set(row[mode]) != set(groups):
            raise ValueError("分组不符")
        for group, stats in row[mode].items():
            for name in ("error", "centered_error", "accuracy", "agreement", "drop"):
                x = stats[name]
                if (x is None and name != "centered_error") or (
                        x is not None and not math.isfinite(x)):
                    raise ValueError("指标缺失或非有限值")
                flat[f"{mode}.{group}.{name}"] = x
            if "layers" in stats and group == "channel":
                flat[mode+".last"] = stats["layers"]["blocks.3.mlp.5"]["error"]
    return flat


def effects(scores, modes):
    out = {}
    for mode, groups in modes.items():
        e = scores[mode+".channel.error"]
        out["D"+mode] = gain(e, scores["A.channel.error"])
        for group in groups[1:]:
            out[f"R{mode}.{group}"] = gain(scores[f"{mode}.{group}.error"], e)
    return out


def summarize_cell(records, modes):
    if len(records) != 4 or {r["seed"] for r in records} != set(SEEDS):
        raise ValueError("每格必须有四个不同的固定种子")
    seeds = {}
    for record in records:
        if [r["c"] for r in record["rows"]] != [0, 1, 2]:
            raise ValueError("校准种子不全")
        scores = mean_fields([flatten(r["methods"], modes) for r in record["rows"]])
        seeds[str(record["seed"])] = dict(scores=scores, effects=effects(scores, modes))
    scores = mean_fields([v["scores"] for v in seeds.values()])
    for seed in seeds.values():
        seed["share_A"] = ratio(seed["scores"]["A.channel.error"], 4*scores["A.channel.error"])
    return dict(seeds=seeds, scores=scores, effects=effects(scores, modes))


def family(values):
    result = mean_fields(values)
    for a, b in ("BC", "CQ", "BQ"):
        if "D"+a in result and "D"+b in result:
            result[f"{a}/{b}"] = ratio(result["D"+a], result["D"+b])
    return result


def verdict(cells, families, enabled):
    graphs = [families[k] for k in ("original", "specified") if k in families]
    results = {}
    seen = SETS["original"] + SETS["specified"]
    if "concentration" in enabled:
        per_seed = [[v["effects"]["DB"] for v in cells[k]["seeds"].values()] for k in seen]
        if any(None in row for row in per_seed):
            results["concentration"] = None
        else:
            results["concentration"] = (
                all(g["DB"] >= .2 and g["DC"] > 0 and g["DQ"] > 0
                    and g["DB"] >= .8*g["DC"] and g["DB"] >= .5*g["DQ"] for g in graphs)
                and all(sum(x > 0 for x in row) >= 3 for row in per_seed))
    details = {}
    if "masking" in enabled:
        defined = all(g[f"R{m}.{grp}"] is not None for g in graphs
                      for m in "ABQ" for grp in ("degree", "random"))
        if defined:
            details["premise"] = all(g["RA.degree"] < .2 for g in graphs)
            for m in "BQ":
                details[m] = all(g[f"R{m}.degree"] >= .2 and g[f"R{m}.random"] < .1
                                 for g in graphs)
        results["masking"] = (details["B"] and details["Q"]) if details.get("premise") else None
    if "upstream" in enabled:
        pairs = [(cells[k]["scores"]["L.last"], cells[k]["scores"]["A.last"])
                 for k in SETS["original"]]
        results["upstream"] = (None if any(None in p for p in pairs)
                               else all(l <= .5*a for l, a in pairs))
    return results, details


def assess(records, enabled=None):
    required = {k: requested(k, enabled) for keys in SETS.values() for k in keys}
    grouped = defaultdict(list)
    for r in records:
        grouped[r["cell"]].append(r)
    if set(grouped) != {k for k, v in required.items() if v}:
        raise ValueError("缺少组合或扩大了验证范围")
    cells = {k: summarize_cell(grouped[k], m) for k, m in required.items() if m}
    families = {}
    for name, keys in SETS.items():
        if all(k in cells for k in keys):
            families[name] = family([cells[k]["effects"] for k in keys])
    flags, details = verdict(cells, families, READINGS if enabled is None else enabled)
    return dict(cells=cells, families=families, verdicts=flags, masking=details)


def c2_verdict(rows, enabled=("long", "late")):
    if len(rows) != 3 or {(r["model"], r["seed"]) for r in rows} != set(C2_CASES):
        raise ValueError("三份超限教师不齐")
    if not enabled or set(enabled) - {"long", "late"}:
        raise ValueError("C2 范围不符")
    checks = {}
    for row in rows:
        a = row["A1024"]
        if not math.isfinite(a) or a <= 0:
            raise ValueError("原误差无效")
        flags = {}
        if "long" in enabled:
            z = row["A4096"]
            if not math.isfinite(z) or z < 0:
                raise ValueError("长时间步误差无效")
            flags.update(reduction=ratio(a, z), inspect=z > a/4,
                         long=(z < 1e-3) if z <= a/8 else None)
        if "late" in enabled:
            b = row["B1024"]
            if not math.isfinite(b) or b < 0:
                raise ValueError("均值干预误差无效")
            flags.update(gain=1-b/a, late=b < 1e-3 and b <= a/2)
        checks[f"{row['model']}/{row['seed']}"] = flags
    verdicts = {}
    for name in enabled:
        flags = [d[name] for d in checks.values()]
        verdicts[name] = None if None in flags else all(flags)
    return dict(checks=checks, verdicts=verdicts)
