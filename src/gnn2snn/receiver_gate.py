"""03e 的整数判据和按图片配对的描述区间。"""
from statistics import mean

import numpy as np

from gnn2snn.convert.receiver_timing import ARMS, SITES

SETS = ("mnist-sp/gin", "cifar10-sp/gin")
SEEDS = (41, 95, 12, 35)
CASES = tuple((cell, s) for cell in SETS for s in SEEDS)


def validate_score(row):
    if any(type(row[k]) is not int or not 0 <= row[k] <= 1000 for k in ("correct", "teacher", "matches")):
        raise ValueError("分类计数不符")
    if (row["accuracy"] != row["correct"]/10 or row["agreement"] != row["matches"]/1000
            or abs(row["drop"] - (row["teacher"]-row["correct"])/10) > 1e-10
            or not 0 <= row["error"] < float("inf") or not 0 <= row["centered_error"] < float("inf")):
        raise ValueError("分数或误差不符")


def summarize(items, arm, reference):
    data = [r[reference] if arm == "A" and reference else r["arms"][arm]["score"] for r in items]
    for v in data:
        validate_score(v)
    n = len(items)*1000
    correct, teacher, matches = [sum(d[k] for d in data) for k in ("correct", "teacher", "matches")]
    # 机制始终在同一轮的实际电流上度量，03a 未保存这些电流。
    layers = [r["arms"][arm]["layers"][k] for r in items for k in SITES[1:]]
    sse, positions = [sum(x[k] for x in layers) for k in ("final_sse", "positions")]
    return dict(correct=correct, teacher=teacher, matches=matches, accuracy=100*correct/n,
                teacher_accuracy=100*teacher/n, drop=100*(teacher-correct)/n, agreement=matches/n,
                error=mean(x["error"] for x in data), centered_error=mean(x["centered_error"] for x in data),
                final_sse=sse, positions=positions, final_mse=sse/positions)


def summarize_all(records, reference=None):
    if [(r["cell"], r["seed"]) for r in records] != list(CASES):
        raise ValueError("两套图、四个教师或次序不符")
    result = {}
    for cell in SETS:
        teachers, items, den = {}, [], set()
        for rec in records:
            if rec["cell"] != cell:
                continue
            rows = rec["rows"]
            if [x["c"] for x in rows] != [0, 1, 2]:
                raise ValueError("校准记录不全")
            for x in rows:
                if set(x["arms"]) != set(ARMS):
                    raise ValueError("四臂不齐")
                if len({v["score"]["teacher"] for v in x["arms"].values()}) != 1:
                    raise ValueError("同批教师成绩不符")
                for arm in ARMS:
                    layers = x["arms"][arm]["layers"]
                    if set(layers) != set(SITES):
                        raise ValueError("层不全")
                    for layer in layers.values():
                        p, s = layer["positions"], layer["final_sse"]
                        if type(p) is not int or p <= 0 or type(s) is not int or not 0 <= s <= 16*p:
                            raise ValueError("时机统计量不符")
                        den.add(p)
            teachers[str(rec["seed"])] = {a: summarize(rows, a, reference) for a in ARMS}
            items.extend(rows)
        if len(den) != 1:
            raise ValueError("各层、各次校准的位置数必须相同")
        total = {a: summarize(items, a, reference) for a in ARMS}
        result[cell] = dict(teachers=teachers, total=total)
    return result


def decide(totals, phase):
    if phase not in ("100", "101"):
        raise ValueError("训练划分不符")
    digits, color = (totals[k]["total"] for k in SETS)
    j = color["J"]["correct"]
    improvements = [s for s, r in totals[SETS[1]]["teachers"].items()
                    if r["J"]["correct"] > r["A"]["correct"]]
    checks = dict(gain=j-color["A"]["correct"] >= 600,
                  agreement=color["J"]["matches"] > color["A"]["matches"],
                  teachers=len(improvements) >= 3,
                  digits=digits["J"]["correct"]-digits["A"]["correct"] >= -120,
                  historical_floor=j >= 5484 if phase == "100" else None)
    criteria = dict(classification=all(v for v in checks.values() if v is not None),
                    controls=j-max(color["M"]["correct"], color["R"]["correct"]) >= 120,
                    timing=color["J"]["final_sse"] < color["A"]["final_sse"])
    return dict(checks=checks, improved_teachers=improvements, criteria=criteria,
                passed=all(criteria.values()), floor_note=None if phase == "100" else "101 不跨批比较")


def assess(records, phase):
    if any(r["phase"] != phase for r in records):
        raise ValueError("不同批不可混用")
    scores = summarize_all(records)
    current = decide(scores, phase)
    alternatives = {}
    if phase == "100":
        for k in ("archive", "legacy_offset"):
            alt = summarize_all(records, k)
            alternatives[k] = dict(verdict=decide(alt, phase),
                                   baseline={c: v["total"]["A"] for c, v in alt.items()})
        if [alternatives["archive"]["baseline"][c]["correct"] for c in SETS] != [8952, 4470]:
            raise ValueError("03a 旧基准不符")
    # 比较每条条件和教师胜负。任何判定不一致均禁止启动确认。
    stable = all(item["verdict"] == current for item in alternatives.values())
    return dict(scores=scores, verdict=current, alternatives=alternatives, stable=stable,
                trigger=stable and current["passed"] and phase == "100")


def intervals(rows, scores):
    data = np.asarray(rows)
    if data.dtype.kind != "i" or data.shape != (1000, 3) or np.any((data < -12) | (data > 12)):
        raise ValueError("每图差值或维度错误")
    expected = [scores["J"]["correct"]-scores[k]["correct"] for k in "AMR"]
    if expected != data.sum(axis=0).tolist():
        raise ValueError("配对差与正答数不一致")
    rng = np.random.Generator(np.random.PCG64(0))
    samples = np.empty((10_000, 3))
    for i in range(0, 10_000, 100):
        indices = rng.integers(0, 1000, size=(100, 1000))
        samples[i:i+100] = data[indices].sum(axis=1)/120
    lo, hi = np.quantile(samples, [.025, .975], axis=0, method="linear")
    return {f"J-{a}": dict(pp=expected[j]/120, low=float(lo[j]), high=float(hi[j]))
            for j, a in enumerate("AMR")}
