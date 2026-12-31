"""04n 从封存位图独立复核，逐位解码、先抽行再抽列、手算线性分位数。"""
from itertools import product
from math import sqrt

import numpy as np
from scipy.special import stdtrit

from direct_export import read
from gcn_scale_verify import close, cross, quantile
from gin_noise import require
from gin_noise_sources import lf

BASE = ("gcn-A gin-A gcn-B gin-B gcn-X2 gcn-X8 gcn-P gcn-P2 gcn-P8 gcn-C "
        "gcn-I gin-I gcn-R gin-R").split()
FORMAL = ["gin-B -gin-A -gcn-B gcn-A", "gcn-X2 -gcn-A", "gcn-X8 -gcn-A",
          "gcn-X2 -gcn-P", "gcn-X2 -gcn-P2", "gcn-X2 -gcn-P8",
          "gcn-X8 -gcn-P", "gcn-X8 -gcn-P2", "gcn-X8 -gcn-P8"]
DESCRIPTIVE = [
    "gcn-B -gcn-A", "gcn-I -gcn-A", "gcn-R -gcn-A", "gcn-B -gcn-I", "gcn-B -gcn-R",
    "gcn-B -gcn-I -gcn-R gcn-A",
    "gin-B -gin-A", "gin-I -gin-A", "gin-R -gin-A", "gin-B -gin-I", "gin-B -gin-R",
    "gin-B -gin-I -gin-R gin-A",
    "gcn-A -gcn-P", "gcn-I -gcn-P", "gcn-R -gcn-P", "gcn-B -gcn-P",
    "gcn-A -gcn-C", "gcn-X2 -gcn-C", "gcn-X8 -gcn-C", "gcn-P2 -gcn-P", "gcn-P8 -gcn-P"]
EXTRA = ["gcn-G -gcn-A", "gcn-G -gcn-P"]


def from_files(root, report):
    seal = read(root/"seal.json")
    files = seal["files"]
    extra = read(root/"budget.json")["with_g"]
    expected = BASE+(["gcn-G"] if extra else [])
    require(all(lf(root/name) == checksum for name, checksum in files.items())
            and lf(root/"seal.json") == report["seal"] and lf(root/"frozen.json") == report["frozen"]
            and report["commit"] == seal["commit"] and report["seeds"] == list(range(1011, 1019))
            and report["with_g"] is extra and set(report["groups"]) == set(expected)
            and report["count"] == len(expected)*8 == seal["count"] and len(files) == 6+32*len(expected),
            "清单、内容或训练编号变化")
    counts, matrices = {}, {}
    for tag in expected:
        group = report["groups"][tag]
        rows, boxes = [], []
        for index, seed in enumerate(range(1011, 1019)):
            name = f"response-{tag}-s{seed}"
            parts = [f"{folder}/{name}.json" for folder in ("training", "reload", "opened", "holdout")]
            require(all(p in files for p in parts), "逐份记录不齐")
            t, r, start, h = (read(root/p) for p in parts)
            require(h["key"] == t["key"] == name and h["card"] == index % 2
                    and all(r[k] == h[k] == start[k] for k in ("weights", "epoch", "key", "training", "card"))
                    and h["weights"] == t["weights_sha256"] and h["epoch"] == t["selected_epoch"]
                    and h["start_ns"] == start["start_ns"] < h["done_ns"], "逐份模型、时间或设备错配")
            raw = bytes.fromhex(h["bitmap"])
            row = [(b >> j) & 1 for b in raw for j in range(8)]
            require(len(row) == 5000 and sum(row) == h["correct"], "位数或正确数错误")
            rows.append(row)
            boxes.append([r["train"], r["val"], sum(row)])
            history = t["history"]
            first = history[0]
            best = max(history, key=lambda x: x["val_score"])
            cut = next((v["epoch"] for v in history if v["lr"] < .004), None)
            require(r["val"] == round(best["val_score"]*50) and r["epoch"] == best["epoch"]
                    and group["traces"][index] == dict(key=name, epochs=len(history), best=r["epoch"],
                        decay=cut, first_loss=[first["train_loss"], first["val_loss"]],
                        best_loss=[best["train_loss"], best["val_loss"]]), "选轮或损失轨迹错配")
        matrices[tag] = np.asarray(rows, dtype=np.int8)
        counts[tag] = np.asarray(boxes, dtype=np.int64)
        for key, values in zip(("f", "v", "u"), (counts[tag]/[350, 50, 50]).T, strict=True):
            close(group[key], values)
            close(group[key+"_mean"], sum(values)/8)
        close(group["u_sd"], np.std(group["u"], ddof=1))
    return matrices, counts


def half_width(groups, tail, widen):
    # 以正确张数为单位计算。各项系数绝对值均为一，方差按独立组相加。
    low, high = [], []
    for arr in groups:
        sd = sqrt(sum((float(v)-sum(arr)/8)**2 for v in arr)/7)
        radius = sqrt(8/7) if widen else 0.
        low.append(max(0., sd-radius)**2)
        high.append((sd+radius)**2)
    if not sum(high):
        return 0.
    df = min(7*sum(x)**2/sum(a*a for a in x) for x in product(*zip(low, high)) if sum(x))
    return -stdtrit(df, tail)*sqrt(sum(high)/8)/50


def alerts(counts, widen):
    out = {}
    refs = {"gcn-A": ["gcn-B", "gcn-I", "gcn-R", "gcn-X2", "gcn-X8", "gcn-G"],
            "gin-A": ["gin-B", "gin-I", "gin-R"], "gcn-P": ["gcn-P2", "gcn-P8"]}
    for base, names in refs.items():
        for tag in names:
            if tag not in counts:
                continue
            f, v, u = (counts[base]-counts[tag]).sum(axis=0)
            causes = (["v"] if v >= 400 else []) + (["u"] if u >= (384 if widen else 400) else [])
            if f >= 14000 and causes:
                out[tag] = causes
    return out


def decision(total, radius, limits, blocked):
    if not blocked:
        if total-radius >= 400 and all(l > 0 for l, _ in limits):
            return "左侧领先"
        if total+radius <= -400 and all(h < 0 for _, h in limits):
            return "右侧领先"
        if all(-1 < l <= h < 1 for l, h in limits):
            return "实用相当"
    return "未定"


def verify(report, matrices, counts, draws=50000):
    a, b = alerts(counts, False), alerts(counts, True)
    require(report["impaired"] == a and report["impaired_sensitive"] == b, "失训判断不同")
    items = FORMAL+DESCRIPTIVE+(EXTRA if "gcn-G" in counts else [])
    decisions = []
    for i, (expression, rec) in enumerate(zip(items, report["tests"], strict=True)):
        weights = {k.lstrip("-"): -1 if k.startswith("-") else 1 for k in expression.split()}
        seed = 46001+i
        role = "primary" if i < 3 else "conjunction" if i < 9 else "descriptive"
        require(rec["seed"] == seed and rec["weights"] == weights and rec["draws"] == draws
                and rec["sensitive_exploration"] == ("gcn-X8" in weights) and rec["phase"] == role,
                "权重、阶段或重抽设置错误")
        groups = [counts[t][:, 2] for t in weights]
        delta = sum(counts[t][:, 2]*v for t, v in weights.items())
        total = int(delta.sum())
        effect = total/400
        close(rec["paired_delta"], delta/50)
        close(rec["delta"], effect)
        paired = sum(matrices[t].astype(np.int16)*v for t, v in weights.items())
        close(paired.sum(axis=1), delta)
        sample = cross(paired, seed, draws)
        levels = {"nominal": .025}
        if i < 9:
            levels["adjusted"] = .05/6
        require(set(rec["welch"]) == set(rec["crossed"]) == set(levels), "区间级别错位")
        for label, tail in levels.items():
            half = half_width(groups, tail, False)
            w = [effect-half, effect+half]
            c = [quantile(sample, p) for p in (tail, 1-tail)]
            close(w, rec["welch"][label])
            close(c, rec["crossed"][label])
        radius = 8*len(weights)
        lo, hi = (total-radius)/400, (total+radius)/400
        margin = radius/400
        width = half_width(groups, tail, True)
        w1, c1 = [lo-width, hi+width], [c[0]-margin, c[1]+margin]
        safe = rec["sensitivity"]
        require(safe["level"] == label, "敏感性级别错误")
        close([lo, hi], safe["points"])
        close(w1, safe["welch"])
        close(c1, safe["crossed"])
        if i >= 9:
            require(not {"raw", "verdict", "open"}.intersection(rec) and "verdict" not in safe,
                    "描述项被判胜负")
            continue
        raw = decision(total, 0, (w, c), any(k in a for k in weights))
        adj = decision(total, radius, (w1, c1), any(k in b for k in weights))
        match = raw if raw == adj else "未定"
        require((rec["raw"], safe["verdict"], rec["verdict"]) == (raw, adj, match), "判定不符")
        decisions.append(match)
    for target, which, start in (("gcn-X2", 1, 3), ("gcn-X8", 2, 6)):
        ok = decisions[which] == "左侧领先"
        win = ok and decisions[start:start+3] == 3*["左侧领先"]
        require(report["gates"][target] == dict(second_open=ok, first=decisions[which],
                all_three=win, impaired=target in b)
                and all(t["open"] is ok for t in report["tests"][start:start+3]), "合取逻辑错误")
    return dict(groups=len(matrices), seeds=8, samples=5000, draws=draws, contrasts=len(items),
                primary=3, conjunction=6, descriptive=len(items)-9, max_abs_tolerance=2.e-10)
