"""03b。先平均误差再比较。强分母在每个数据集、每种建图内单独选定。"""

import math
from collections import defaultdict

from gnn2snn.attribution_gate import GROUPS, SEEDS, SETS, flatten, mean_fields


def scores(row, gin):
    data = {name: row[name] for name in ("new", "old")}
    result = flatten(data, dict.fromkeys(data, GROUPS))
    for name, methods in data.items():
        for g, stats in methods.items():
            key = f"{name}.{g}"
            cal = row["cal_error"][name][g]
            if not math.isfinite(cal) or cal < 0 or stats["error"] < 0:
                raise ValueError("校准或调试误差异常")
            result[f"cal.{key}"] = cal
            if not gin:
                continue
            layers = stats["layers"]
            if set(layers) != {f"blocks.{j}.mlp.{i}" for j in range(4) for i in (2, 5)}:
                raise ValueError("缺少 GIN 层")
            for site, item in layers.items():
                for field in ("error", "bias"):
                    x = item[field]
                    if x is not None and not math.isfinite(x):
                        raise ValueError("层指标异常")
                    result[f"{key}.{site}.{field}"] = x
    return result


def effects(s):
    out = {}
    for cal in (False, True):
        prefix = "cal." if cal else ""

        def error(method, g):
            return s[prefix + method + "." + g + ("" if cal else ".error")]

        a, b = error("new", "channel"), error("old", "channel")
        if min(a, b) <= 0:
            raise ValueError("判定分母无效")
        for g in ("degree", "random"):
            out[f"{prefix}R.{g}"] = 1 - error("new", g) / a
            out[f"{prefix}R*.{g}"] = 1 - error("new", g) / min(a, b)
            out[f"{prefix}old.{g}"] = 1 - error("old", g) / b
    return out


def summarize(records, gin):
    if len(records) != 4 or {r["seed"] for r in records} != set(SEEDS):
        raise ValueError("四份固定教师不齐")
    per_seed = {}
    for r in records:
        if [x["c"] for x in r["rows"]] != [0, 1, 2]:
            raise ValueError("校准种子不齐")
        stats = mean_fields([scores(row, gin) for row in r["rows"]])
        per_seed[str(r["seed"])] = dict(scores=stats, effects=effects(stats))
    pooled = mean_fields([v["scores"] for v in per_seed.values()])
    return dict(seeds=per_seed, scores=pooled, effects=effects(pooled))


def verdict(families):
    def passes(key, name):
        scores = families[key]
        return scores[name + ".degree"] >= .2 and scores[name + ".random"] < .1

    return dict(primary=all(passes("original", name) for name in ("R", "R*")),
                R=passes("original", "R"), strong=passes("original", "R*"),
                P1=passes("specified", "R"), P1_strong=passes("specified", "R*"),
                P2=families["mlp"]["R.degree"] < .1,
                P2_strong=families["mlp"]["R*.degree"] < .1)


def assess(records):
    grouped = defaultdict(list)
    for row in records:
        grouped[row["cell"]].append(row)
    if set(grouped) != {cell for cells in SETS.values() for cell in cells}:
        raise ValueError("组合不齐或超出范围")
    cells = {k: summarize(rows, k not in SETS["mlp"]) for k, rows in grouped.items()}
    family = {k: mean_fields([cells[cell]["effects"] for cell in keys])
              for k, keys in SETS.items()}
    last = cells["cifar10-sp/gin"]["scores"]["new.channel.blocks.3.mlp.5.error"]
    if last is None:
        raise ValueError("缺少末层读数")
    return dict(cells=cells, families=family, verdicts=verdict(family),
                last_error=last, mechanism=last < .5)
