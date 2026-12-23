"""03c 的原图主判定、三版强参照和附报机制。"""

import math
from collections import defaultdict

from gnn2snn.attribution_gate import GROUPS, SEEDS, SETS, mean_fields
from gnn2snn.convert.attribution import LAST
from gnn2snn.convert.pool_threshold import sites
from gnn2snn.if_threshold_gate import scores as node_scores

METHODS = ("old", "node", "new")


def scores(row, gin):
    result = node_scores(row, gin)
    # 03b 字段按与本轮相同的指标规范验证。
    other = node_scores(dict(row, new=row["node"],
                             cal_error=dict(row["cal_error"], new=row["cal_error"]["node"])), gin)
    for k, x in other.items():
        if k.startswith(("new.", "cal.new.")):
            result[k.replace("new.", "node.", 1)] = x
    keys, _ = sites("gin" if gin else "mlp")
    for method in METHODS:
        layers = row["pooled"][method]
        if set(layers) != set(keys):
            raise ValueError("图级激活位置不符")
        for k, item in layers.items():
            for metric in ("raw", "corrected"):
                x = item[metric]
                if not math.isfinite(x) or x < 0:
                    raise ValueError("图级激活误差无效")
                result[f"pool.{method}.{k}.{metric}"] = x
        if gin:
            x = result[f"{method}.channel.{LAST}.bias"]
            if x is None:
                raise ValueError("末层偏置缺失")
            result[f"{method}.abs_bias"] = abs(x)
    return result


def effects(stats):
    result = {}
    for cal in ("", "cal."):
        def e(method, g):
            return stats[f"{cal}{method}.{g}" + ("" if cal else ".error")]

        denom = min(e(m, "channel") for m in METHODS)
        if denom <= 0 or not math.isfinite(denom):
            raise ValueError("三版参照分母无效")
        for g in GROUPS[1:]:
            for m in METHODS:
                label = "R" if m == "new" else m
                result[f"{cal}{label}.{g}"] = 1 - e(m, g) / e(m, "channel")
            result[f"{cal}R**.{g}"] = 1 - e("new", g) / denom
    if not all(map(math.isfinite, result.values())):
        raise ValueError("非有限降幅")
    return result


def cell(records, gin):
    if len(records) != 4 or {r["seed"] for r in records} != set(SEEDS):
        raise ValueError("教师种子不齐")
    seeds = {}
    for record in records:
        if [r["c"] for r in record["rows"]] != [0, 1, 2]:
            raise ValueError("校准种子不齐")
        data = mean_fields([scores(r, gin) for r in record["rows"]])
        seeds[str(record["seed"])] = dict(scores=data, effects=effects(data))
    data = mean_fields([v["scores"] for v in seeds.values()])
    return dict(scores=data, effects=effects(data), seeds=seeds)


def assess(rows):
    blocks = defaultdict(list)
    for row in rows:
        blocks[row["cell"]].append(row)
    if set(blocks) != {k for family in SETS.values() for k in family}:
        raise ValueError("组合不齐或越界")
    cells = {k: cell(v, k not in SETS["mlp"]) for k, v in blocks.items()}
    families = {k: mean_fields([cells[f]["effects"] for f in names]) for k, names in SETS.items()}

    def ok(k, metric):
        f = families[k]
        return f[f"{metric}.degree"] >= .2 and f[f"{metric}.random"] < .1

    flags = dict(R=ok("original", "R"), strong=ok("original", "R**"),
                 P1=ok("specified", "R"), P1_strong=ok("specified", "R**"),
                 P2=families["mlp"]["R.degree"] < .1, P2_strong=families["mlp"]["R**.degree"] < .1)
    flags["primary"] = flags["R"] and flags["strong"]
    data = cells["cifar10-sp/gin"]["scores"]
    signed = data[f"new.channel.{LAST}.bias"]
    current, old = data["new.channel.error"], data["old.channel.error"]
    mechanism = dict(signed=signed, mean_absolute=data["new.abs_bias"], error=current, old=old,
                     supported=abs(signed) < .12 and current <= old)
    return dict(cells=cells, families=families, verdicts=flags, mechanism=mechanism)
