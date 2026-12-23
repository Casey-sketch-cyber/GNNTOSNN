"""03d。按未舍入、先平均误差再作比值的口径核验。"""

import math
from collections import defaultdict

from gnn2snn.attribution_gate import SEEDS, SETS, mean_fields
from gnn2snn.convert.attribution import LAST
from gnn2snn.convert.pool_threshold import sites
from gnn2snn.convert.static_bias import BASES, variants

COMPARISONS = {"degree": "DC", "random": "RC", "CD": "CD", "CR": "CR", "DD": "DD", "RR": "RR"}
CHANNELS = BASES + ("old_CC", "CC", "pool_CC")


def scores(row, kind):
    expected = set(variants(kind))
    if (set(row["metrics"]) != expected or set(row["base"]) != set(BASES)
            or set(row["cal"]) != expected.union(BASES)):
        raise ValueError("校准、原参照或新版本缺漏")
    result = {}
    for key, x in row["cal"].items():
        if not 0 <= x < math.inf:
            raise ValueError("校准读数异常")
        result[f"cal.{key}"] = x
    for key, x in row["base"].items():
        if not 0 <= x < math.inf:
            raise ValueError("参照值异常")
        result[f"{key}.error"] = x
    if kind == "gin":
        layers = {f"blocks.{i}.mlp.{k}" for i in range(4) for k in (2, 5)}
        result["node_last_corrected"] = row["node_last_corrected"]
        if not 0 <= result["node_last_corrected"] < math.inf:
            raise ValueError("03b 末层读数无效")
    else:
        layers = {f"embed.{i}" for i in (1, 3, 5, 7)} | {"head.1", "head.3"}
    for key, values in row["metrics"].items():
        for name in ("error", "accuracy", "drop", "agreement", "centered_error"):
            v = values[name]
            if not math.isfinite(v) or (name != "drop" and v < 0):
                raise ValueError("得分指标异常")
            result[f"{key}.{name}"] = v
        if set(values["layers"]) != layers or set(values["pool"]) != set(sites(kind)[0]):
            raise ValueError("逐层或池化位置与登记不符")
        if kind == "gin" and set(values["by_degree"]) != layers | {"all"}:
            raise ValueError("按度明细不齐")
        if kind == "gin":
            degrees = set(values["by_degree"]["all"])
            for items in values["by_degree"].values():
                if not degrees or set(items) != degrees:
                    raise ValueError("各层入度范围不齐")
                for rec in items.values():
                    if (len(rec) != 4 or not rec[2] > 0 or rec[3] is None
                            or any(v is not None and not math.isfinite(v) for v in rec)):
                        raise ValueError("按度明细格式或数值无效")
        for layer, record in values["layers"].items():
            for field in ("error", "bias"):
                x = record[field]
                if x is not None and not math.isfinite(x):
                    raise ValueError("逐层误差非有限")
                result[f"{key}.{layer}.{field}"] = x
        for layer, record in values["pool"].items():
            for field in ("raw", "corrected"):
                x = record[field]
                if not 0 <= x < math.inf:
                    raise ValueError("池化指标异常")
                result[f"{key}.pool.{layer}.{field}"] = x
        if kind == "gin":
            x = result[f"{key}.{LAST}.bias"]
            if x is None:
                raise ValueError("末层偏置缺失")
            result[f"{key}.abs_bias"] = abs(x)
    return result


def effects(s):
    out = {}
    for prefix in ("", "cal."):
        def e(name):
            return s[prefix+name+("" if prefix else ".error")]

        def reduction(value, base):
            if not base > 0 or not math.isfinite(base):
                raise ValueError("判定分母无效")
            return 1-value/base

        best = min(e(k) for k in CHANNELS)
        for label, key in COMPARISONS.items():
            out[prefix+"R."+label] = reduction(e(key), e("CC"))
            out[prefix+"strong."+label] = reduction(e(key), best)
        for a, b in (("DD", "CD"), ("DD", "DC"), ("RR", "CR"), ("RR", "RC")):
            out[f"{prefix}{a}_vs_{b}"] = reduction(e(a), e(b))
        out[prefix+"D_ch"] = reduction(e("CC"), min(e(k) for k in BASES))
    if not all(math.isfinite(v) for v in out.values()):
        raise ValueError("降幅非有限")
    return out


def cell(records, kind):
    if len(records) != 4 or {v["seed"] for v in records} != set(SEEDS):
        raise ValueError("教师种子不齐")
    seeds = {}
    for r in records:
        if [item["c"] for item in r["rows"]] != [0, 1, 2]:
            raise ValueError("校准种子不齐")
        values = mean_fields([scores(item, kind) for item in r["rows"]])
        seeds[str(r["seed"])] = dict(scores=values, effects=effects(values))
    means = mean_fields([v["scores"] for v in seeds.values()])
    return dict(scores=means, effects=effects(means), seeds=seeds,
                best_channels=[k for k in CHANNELS if means[k+".error"] ==
                               min(means[m+".error"] for m in CHANNELS)])


def verdicts(families):
    def passes(f, key):
        r = families[f]
        return r[key+".degree"] >= .2 and r[key+".random"] < .1

    return dict(primary=passes("original", "R") and passes("original", "strong"),
                R=passes("original", "R"), strong=passes("original", "strong"),
                P1=passes("specified", "R"), P1_strong=passes("specified", "strong"),
                P2=families["mlp"]["R.degree"] < .1, P2_strong=families["mlp"]["strong.degree"] < .1)


def mechanism(cifar):
    s = cifar["scores"]
    e = s["CC.error"]
    old = s["old.error"]
    readout = s["C_out.error"]
    signed = s[f"CC.{LAST}.bias"]
    current = s[f"CC.pool.{LAST}.corrected"]
    if readout <= 0:
        raise ValueError("只校正读出误差分母无效")
    d = cifar["effects"]["D_ch"]
    return dict(supported=e <= old and e <= .95*readout, error=e, old=old,
                readout=readout, gain_over_readout=1-e/readout, signed=signed,
                mean_absolute=s["CC.abs_bias"], transfer=abs(signed) <= .05,
                D_ch=d, exploratory=d >= .15, pool=current, node_pool=s["node_last_corrected"],
                pool_improved=current < s["node_last_corrected"])


def assess(records):
    by_cell = defaultdict(list)
    for r in records:
        by_cell[r["cell"]].append(r)
    if set(by_cell) != set().union(*SETS.values()):
        raise ValueError("格子不齐或越界")
    cells = {k: cell(rows, "mlp" if k in SETS["mlp"] else "gin") for k, rows in by_cell.items()}
    families = {f: mean_fields([cells[k]["effects"] for k in names]) for f, names in SETS.items()}
    return dict(cells=cells, families=families, verdicts=verdicts(families),
                mechanism=mechanism(cells["cifar10-sp/gin"]))
