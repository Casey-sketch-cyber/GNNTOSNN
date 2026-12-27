"""05b 按图计数、同签名等权及预登记的外折对比，不在样本级反复试配置。"""
from fractions import Fraction
from math import sqrt

import numpy as np
from scipy.stats import t

from .base import FOLDS, need
from .spec import ABLATED, ALL, CANDIDATE, CONFIRM, EPOCHS, NETS, SCREEN, STRONG

NAMES = {
    "gin": "GIN", "ginr": "GIN · 图求和", "gind": "GIN-D", "gindr": "GIN-D · 图求和",
    "mean": "邻居均值", "meanr": "邻居均值 · 图求和", "meand": "邻居均值-D",
    "meandr": "邻居均值-D · 图求和", "linear": "单线性-D", "gcn": "GCN-D",
    "sage": "GraphSAGE-D", "pna": "PNA-D", "deepsets": "DeepSets-D",
    "broadcast": "全图广播-D", "switch": "保度换边-D", "size": "规模树",
    "degree": "度统计树", "local": "局部统计树", "ldp": "局部统计 SVM",
    "wl": "WL 子树核", "oa": "WL 交集核",
}
CONTRASTS = {
    "plain_gap": {"gin": 1, "mean": -1},
    "explicit_gap": {"gind": 1, "meand": -1},
    "gap_reduction": {"gin": 1, "mean": -1, "gind": -1, "meand": 1},
    "gin_d": {"gind": 1, "gin": -1},
    "mean_d": {"meand": 1, "mean": -1},
    "sum_plain_gap": {"ginr": 1, "meanr": -1},
    "sum_explicit_gap": {"gindr": 1, "meandr": -1},
    "sum_gap_reduction": {"ginr": 1, "meanr": -1, "gindr": -1, "meandr": 1},
    "sum_gin_d": {"gindr": 1, "ginr": -1},
    "sum_mean_d": {"meandr": 1, "meanr": -1},
    "readout_gin": {"ginr": 1, "gin": -1},
    "readout_mean": {"meanr": 1, "mean": -1},
    "readout_gind": {"gindr": 1, "gind": -1},
    "readout_meand": {"meandr": 1, "meand": -1},
    "readout_plain_gap_change": {"ginr": 1, "meanr": -1, "gin": -1, "mean": 1},
    "readout_explicit_gap_change": {"gindr": 1, "meandr": -1, "gind": -1, "meand": 1},
    "degree_over_size": {"degree": 1, "size": -1},
    "local_over_degree": {"local": 1, "degree": -1},
}


def grouped(y, g, outputs, classes):
    """仅在唯一计分时调用。保留各类混淆计数及各类组大小的总正确数。"""
    need(len(y) == len(g) and set(outputs) == set(ALL), "标签或模型缺漏")
    ids, counts = np.unique(g, return_inverse=True, return_counts=True)[1:]
    sizes = counts[ids]
    sizes_present = np.unique(sizes)
    n = len(y)
    record = {}
    for method in ALL:
        rows = outputs[method]
        seeds = CONFIRM if method in NETS else (SCREEN,)
        need(rows.shape == (len(seeds), n), "图或训练号数错误")
        runs = []
        for seed, pred in zip(seeds, rows, strict=True):
            hit = y == pred
            cross = np.bincount(y*classes+pred, minlength=classes**2).reshape(classes, classes)
            by_size = [[int(k), int((sizes == k).sum()), int(hit[sizes == k].sum())]
                       for k in sizes_present]
            need(cross.sum() == n and np.trace(cross) == hit.sum()
                 and sum(r[2] for r in by_size) == int(hit.sum()), "正确数不守恒")
            runs.append({"seed": seed, "confusion": cross.tolist(), "by_size": by_size})
        record[method] = runs
    return record


def rates(run):
    cm = run["confusion"]
    n = sum(map(sum, cm))
    hits = sum(row[i] for i, row in enumerate(cm))
    balanced = sum(Fraction(row[i], sum(row)) for i, row in enumerate(cm))/len(cm)
    groups = sum(Fraction(m, k) for k, m, _ in run["by_size"])
    correct = sum(Fraction(a, k) for k, _, a in run["by_size"])
    need(groups.denominator == 1 and sum(m for _, m, _ in run["by_size"]) == n, "组数不正确")
    return {"accuracy": Fraction(100*hits, n), "balanced": 100*balanced,
            "group": 100*correct/groups}


def average(xs):
    return sum(xs)/len(xs)


def interval(d):
    need(len(d) == 10, "需完整十折")
    mu = average(d)
    sd = float(np.std(np.array(d, dtype=np.float64), ddof=1))
    half = float(t.ppf(.975, 9))*sqrt(.1+1/8)*sd
    return {"mean": float(mu), "sd": sd, "lo": float(mu)-half, "hi": float(mu)+half,
            "positive": sum(x > 0 for x in d), "tied": sum(x == 0 for x in d),
            "folds": list(map(float, d))}


def aggregate(folds):
    need(len(folds) == 10, "外折缺失")
    all_rates = {}
    table = {}
    for method in ALL:
        items = [[rates(row) for row in fold[method]] for fold in folds]
        all_rates[method] = {}
        entry = {}
        for metric in ("accuracy", "balanced", "group"):
            vals = [average([s[metric] for s in ss]) for ss in items]
            all_rates[method][metric] = vals
            entry[metric] = float(average(vals))
        acc = all_rates[method]["accuracy"]
        entry["folds"] = list(map(float, acc))
        entry["sd_folds"] = float(np.std(entry["folds"], ddof=1))
        if method in NETS:
            by_seed = [[float(m["accuracy"]) for m in row] for row in items]
            entry["seed_means"] = np.mean(by_seed, axis=0).tolist()
            entry["within_fold_sd"] = float(np.std(by_seed, axis=1, ddof=1).mean())
        table[method] = entry
    return all_rates, table


def replay(past):
    """只从既有 V 轨迹回放旧规则在相同配置下的停止点。没有读取 H。"""
    key, when, last = None, 0, 0
    for i, (n, ce) in enumerate(past[:100], 1):
        last = i
        if key is None or (n, -ce) > key:
            key, when = (n, -ce), i
        if i-when == 15:
            break
    return [when, last]


def spread(x):
    return [float(v) for v in np.quantile(x, [0, .25, .5, .75, 1])]


def diagnosis(trials):
    out = {}
    for method in ALL:
        final = [r for r in trials if r["method"] == method and r["final"]]
        screen = [r for r in trials if r["method"] == method and r["seed"] == SCREEN]
        need(len(final) == (30 if method in NETS else 10) and len(screen) == 40,
             "确认或筛选数错误")
        train = [100*r["train_correct"]/r["nt"] for r in final]
        valid = [100*r["v_correct"]/r["nv"] for r in final]
        rec = {"train": average(train), "valid": average(valid),
               "selection": np.bincount([r["config"] for r in final
                                         if r["seed"] in (CONFIRM[0], SCREEN)], minlength=4).tolist(),
               "selected": spread([r["chosen"] for r in final]),
               "stopped": spread([r["stopped"] for r in final]), "limited": False,
               "seconds": sum(r["seconds"] for r in trials if r["method"] == method)}
        if method in NETS:
            rec.update({"parameters": final[0]["parameters"],
                        "train_loss": average([r["train_loss"] for r in final]),
                        "v_loss": average([r["v_loss"] for r in final]),
                        "at_cap": sum(r["stopped"] == EPOCHS for r in final),
                        "near_majority": sum(100*(r["train_correct"]-r["majority"]) <= 2*r["nt"]
                                             for r in final),
                        "old_selected": spread([r["old"][0] for r in final]),
                        "old_stopped": spread([r["old"][1] for r in final]),
                        "selected_later": sum(r["chosen"] > r["old"][0] for r in final)})
            changes = 0
            for fold in FOLDS:
                options = [r for r in screen if r["fold"] == fold]
                need(sorted(r["config"] for r in options) == list(range(4)), "缺筛选配置")
                prior = max(options, key=lambda r: (r["old_v"][0], -r["old_v"][1], -r["config"]))
                actual = {r["config"] for r in final if r["fold"] == fold}
                need(len(actual) == 1, "确认配置不同")
                changes += prior["config"] not in actual
            rec["screen_changed"] = changes
            need(all(r["parameters"] == rec["parameters"] for r in final), "参数量改变")
            rec["limited"] = rec["at_cap"] >= 15 or rec["near_majority"] >= 15
        out[method] = rec
    return out


def compare_methods(values, weights):
    def differences(metric):
        return [sum(c*values[k][metric][i] for k, c in weights.items()) for i in FOLDS]
    return {k: interval(differences(k)) for k in ("accuracy", "balanced", "group")}


def evaluate(folds, trials, switch_ok):
    values, table = aggregate(folds)
    diagnostics = diagnosis(trials)
    paired = {}
    for other in ALL:
        if other == CANDIDATE:
            continue
        result = compare_methods(values, {CANDIDATE: 1, other: -1})
        raw = values[CANDIDATE]["accuracy"]
        delta = average(raw)-average(values[other]["accuracy"])
        limited = diagnostics[CANDIDATE]["limited"] or diagnostics[other]["limited"]
        sufficient = other != "switch" or switch_ok
        gate = delta >= 2 and result["accuracy"]["lo"] > 0 and not limited and sufficient
        registered = other in STRONG+ABLATED
        status = "descriptive"
        if registered:
            status = "unresolved" if limited or not sufficient else ("met" if gate else "missed")
        result.update({"limited": limited, "pass": bool(gate) if registered else None,
                       "status": status, "switch_sufficient": sufficient})
        paired[other] = result
    interactions = {name: compare_methods(values, terms) for name, terms in CONTRASTS.items()}
    for name, terms in CONTRASTS.items():
        interactions[name]["limited_methods"] = [m for m in ALL if m in terms and diagnostics[m]["limited"]]

    def overall(methods):
        states = {paired[m]["status"] for m in methods}
        if states == {"met"}:
            return "met"
        if "missed" in states:
            return "mixed" if "unresolved" in states else "missed"
        return "unresolved"

    leading = max(average(values[m]["accuracy"]) for m in ALL)
    top = [m for m in ALL if average(values[m]["accuracy"]) == leading]
    result = {
        "adjacency": all(paired[m]["pass"] for m in ABLATED),
        "sum": paired["meand"]["pass"],
        "strong": all(paired[m]["pass"] for m in STRONG),
        "strong_pass": [m for m in STRONG if paired[m]["pass"]],
        "top_by_mean": top,
        "status": {"adjacency": overall(ABLATED), "sum": overall(("meand",)),
                   "strong": overall(STRONG)},
    }
    return {"models": table, "diagnostics": diagnostics, "paired": paired,
            "contrasts": interactions, "decision": result}
