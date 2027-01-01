"""04o 用独立实现核对五个主差值、描述项、失训保护和交换门槛。

不导入主统计程序。先按编号直接索引、再按图索引，端点用排好序的样本手算。
"""
from fractions import Fraction
from itertools import product
from math import sqrt
from statistics import median, stdev

import numpy as np
from scipy.special import stdtrit

from gcn_scale_verify import close, quantile
from gin_noise import require

PRIMARY = ("IL0 IO0", "IL* RO*", "IL* RL*", "T B", "T P")
AUX = (
    "ID0 IO0", "IH0 IO0", "IL0 IH0", "IL0 ID0", "RL0 RO0", "ZL0 ZO0",
    "IL0 IO0 RL0 RO0", "IL0 IO0 ZL0 ZO0", "IO0 RO0", "IL0 RL0", "IO0 ZO0",
    "IL0 ZL0", "IL* ZO*", "IL* ZL*", "RL* RO*", "ZL* ZO*", "IL* IL0",
    "RO* RO0", "RL* RL0", "ZO* ZO0", "ZL* ZL0", "P B", "B IO0", "T IO0",
    "separate sum", "sum IO0", "sum branches", "B separate")
# 先检查同一机制内的零档，调参组别名随后继承。
REFERENCES = {
    "IO0": "IO0", "IL0": "IO0", "ID0": "IO0", "IH0": "IO0",
    "RO0": "RO0", "RL0": "RO0", "ZO0": "ZO0", "ZL0": "ZO0",
    "IL*": "IL0", "RO*": "RO0", "RL*": "RL0", "ZO*": "ZO0", "ZL*": "ZL0",
    "B": "B", "T": "B", "P": "B"}
GATES = ("readout", "relu", "relu", "synchrony", "synchrony")


def resample(differences, seed, draws):
    n, m = differences.shape
    random = np.random.Generator(np.random.PCG64(seed))
    sums = np.empty(draws, dtype=np.int64)
    for start in range(0, draws, 128):
        b = min(128, draws-start)
        r = random.integers(n, size=(b, n))
        c = random.integers(m, size=(b, m), dtype=np.int32)
        # 最坏为 16×2，跨图求和用 int64。
        by_graph = differences[r].sum(axis=1, dtype=np.int16)
        sums[start:start+b] = by_graph[np.arange(b)[:, None], c].sum(axis=1, dtype=np.int64)
    return np.sort(sums)/(n*50)


def width(values, tail, protected):
    n = len(values[0])
    radius = sqrt(n/(n-1)) if protected else 0.
    spread = [stdev(map(int, row)) for row in values]
    boxes = [(max(0., s-radius)**2, (s+radius)**2) for s in spread]
    if not any(b for _, b in boxes):
        return 0.
    degrees = min((n-1)*sum(v)**2/sum(x*x for x in v) for v in product(*boxes) if sum(v))
    return -stdtrit(degrees, tail)*sqrt(sum(b for _, b in boxes)/n)/50


def flags(counts, aliases, radius):
    found = {}
    for key, ref in REFERENCES.items():
        target, base = counts[key], counts[ref]
        n = min(len(target), len(base))
        r, v, w = map(int, (base[:n]-target[:n]).sum(axis=0))
        low = sum(map(int, target[:, 0])) <= len(target)*6000
        w_min = (50-2*radius)*n if ref != key else 50*n
        alert = low or (r >= 1500*n and (v >= 50*n or w >= w_min))
        row = dict(absolute_n=len(target), n=n, drop=dict(r=r, v=v, w=w), low=low,
                   ref=ref, radius=radius, flags=alert)
        if key.endswith("*") and aliases[key][:8] == aliases[ref][:8]:
            row.update(inherited=ref, flags=alert or found[ref]["flags"])
        found[key] = row
    return found


def activity(changes, report):
    layers = report["layers"]
    require(len(layers) == 4, "交换层数错误")
    passed = []
    for i, layer in enumerate(layers):
        rows = [event["edge_counts"][i] for event in changes]
        total, eligible = [list(col) for col in list(zip(*rows, strict=True))[:2]]
        require(layer["layer"] == i+1 and layer["total"] == total and layer["active"] == eligible
                and layer["all_nonzero"] == all(eligible), "活跃分母错误")
        close(layer["active_weighted"], sum(eligible)/sum(total))
        close(layer["active_fraction"], [a/t for a, t in zip(eligible, total, strict=True)])
        for j, key in enumerate(("count", "degree", "voltage")):
            item = layer["changes"][key]
            events = [r[j+2] for r in rows]
            frac = [Fraction(k, a) if a else None for k, a in zip(events, eligible, strict=True)]
            good = [v for v in frac if v is not None]
            mid = median(good) if good else None
            require(events == item["changed"] and item["fraction"] ==
                    [float(v) if v is not None else None for v in frac], "置乱计数错误")
            if mid is None:
                require(item["median"] is None, "无分母不应报告比例")
            else:
                close(float(mid), item["median"])
            close(item["all_fraction"], [k/t for k, t in zip(events, total, strict=True)])
            close(item["all_weighted"], sum(events)/sum(total))
            rms = [row["rms"][i][j] for row in changes]
            close(item["rms"], rms)
            close(item["rms_mean"], sum(rms)/len(rms))
            if j == 0:
                passed.append(all(eligible) and mid >= Fraction(1, 5))
                require(layer["threshold_met"] == passed[-1], "单层交换门槛不符")
    identified = all(passed[1:])
    require(report["identified"] == identified, "第 2–4 层交换门槛不符")
    return identified


def decide(total, threshold, margin, intervals, impaired):
    if not impaired:
        if total-margin >= threshold and all(a > 0 for a, _ in intervals):
            return "左侧领先"
        if total+margin <= -threshold and all(b < 0 for _, b in intervals):
            return "右侧领先"
        if all(-1 < a <= b < 1 for a, b in intervals):
            return "实用相当"
    return "未定"


def verify(report, hits, counts, measured, draws=50000):
    nmain = len(hits["IO0"])
    require(nmain in (8, 16) and report["n"] == nmain and report["draws"] == draws
            and report["tails"] == dict(nominal=.025, adjusted=.05/6)
            and len(report["tests"]) == 5 and len(report["descriptive"]) == len(AUX),
            "主检数、样本数或区间级别变化")
    aliases = report["aliases"]
    raw_flags, safe_flags = (flags(counts, aliases, m) for m in (0, 1))
    require(report["flags"] == raw_flags and report["sensitive"] == safe_flags, "失训记录错误")
    eligible = activity(measured, report["exchange"])
    decisions, skipped = {}, 0
    for i, (formula, rec) in enumerate(zip(PRIMARY+AUX,
                                         report["tests"]+report["descriptive"], strict=True)):
        primary = i < 5
        name = GATES[i] if primary else "descriptive"
        n = nmain if primary else 8
        seed = 47101+i
        labels = formula.split()
        combo = list(zip(labels, [1, -1, -1, 1][:len(labels)], strict=True))
        diff = sum(s*hits[k][:n].astype(np.int8) for k, s in combo)
        by_id = sum(s*counts[k][:n, 2] for k, s in combo)
        total = int(by_id.sum())
        denom = 50*n
        effect = total/denom
        close(diff.sum(1), by_id)
        close(rec["paired_delta"], by_id/50)
        close(rec["delta"], effect)
        require(rec["test"] == name and rec["primary"] == primary and rec["seed"] == seed
                and rec["labels"] == labels and rec["n"] == n, "对照顺序、方向或编号错误")
        if not primary:
            require(not set(rec).intersection(("verdict", "raw", "sensitivity", "impaired")),
                    "描述项带有主检判定")
        duplicate = len(labels) == 2 and aliases[labels[0]][:n] == aliases[labels[1]][:n]
        if duplicate:
            require(not primary and not diff.any() and rec["shared"] and rec["draws"] == 0
                    and rec["weights"] == {} and rec["crossed"] == rec["welch"] ==
                    {"nominal": [0., 0.]}, "共享组不应重复重抽")
            skipped += 1
            continue
        require(not rec["shared"] and rec["draws"] == draws and rec["weights"] == dict(combo),
                "系数或重抽数量错误")
        sample = resample(diff, seed, draws)
        groups = [counts[k][:n, 2] for k in labels]
        levels = {"nominal": .025}
        if primary:
            levels.update(adjusted=.05/6)
        require(set(rec["welch"]) == set(levels) == set(rec["crossed"]), "区间数量不符")
        for kind, tail in levels.items():
            half = width(groups, tail, False)
            w = [effect-half, effect+half]
            c = [quantile(sample, p) for p in (tail, 1-tail)]
            close(rec["welch"][kind], w)
            close(rec["crossed"][kind], c)
        if not primary:
            continue
        margin = n*len(labels)
        low, high = (total-margin)/denom, (total+margin)/denom
        half = width(groups, .05/6, True)
        wc = [low-half, high+half]
        cc = [c[0]-margin/denom, c[1]+margin/denom]
        safe = rec["sensitivity"]
        close(safe["points"], [low, high])
        close(safe["welch"], wc)
        close(safe["crossed"], cc)
        care = set(labels)
        if i >= 3:
            care.update(("IO0", "B"))
        a, b = [sorted(k for k in care if f[k]["flags"]) for f in (raw_flags, safe_flags)]
        plain = decide(total, denom, 0, (w, c), a)
        outer = decide(total, denom, margin, (wc, cc), b)
        blocked = i >= 3 and not eligible
        verdict = plain if plain == outer and not blocked else "未定"
        require((a, b, plain, outer, blocked, verdict) == (rec["impaired"], safe["impaired"],
                rec["raw"], safe["verdict"], rec["exchange_failed"], rec["verdict"]), "主检判定不符")
        decisions.setdefault(name, []).append(verdict)
    require(report["gates"] == {k: dict(components=v, passed=set(v) == {"左侧领先"})
                                for k, v in decisions.items()}, "主检合取错误")
    return dict(primary=3, components=5, descriptive=len(AUX), aliases_skipped=skipped,
                draws=draws, absolute_tolerance=2.e-10, samples=5000, n=nmain)
