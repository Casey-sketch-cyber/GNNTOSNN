"""03f 的登记判据。只让 S 参加判定，H、E 与低预算组不能候补。"""
import math
from statistics import mean

import numpy as np

from gnn2snn.convert.output_metrics import PAIRS
from gnn2snn.convert.output_search import ARMS
from gnn2snn.receiver_gate import CASES, SEEDS, SETS, validate_score

REFERENCES = ("archive", "receiver", "legacy_offset")
OLD = {SETS[0]: 10565, SETS[1]: 5199}


def summarize(rows, arm, baseline=None):
    scores = [r[baseline] if arm == "A" and baseline else r["arms"][arm]["score"] for r in rows]
    for score in scores:
        validate_score(score)
    n = len(rows)*1000
    correct, teacher, matches = [sum(s[k] for s in scores) for k in ("correct", "teacher", "matches")]
    return dict(correct=correct, teacher=teacher, matches=matches, accuracy=100*correct/n,
                teacher_accuracy=100*teacher/n, drop=100*(teacher-correct)/n, agreement=matches/n,
                error=mean(r["error"] for r in scores), centered_error=mean(
                    r["centered_error"] for r in scores))


def collect(records, phase, baseline=None):
    if (phase not in ("100", "101") or any(r["phase"] != phase for r in records)
            or [(r["cell"], r["seed"]) for r in records] != list(CASES)
            or baseline is not None and (phase != "100" or baseline not in REFERENCES)):
        raise ValueError("批次、数据集、教师或参照不符")
    arms = ARMS if phase == "100" else (*ARMS, "M")
    out = {}
    for cell in SETS:
        teachers, items = {}, []
        for record in records:
            if record["cell"] != cell:
                continue
            rows = record["rows"]
            if [r["c"] for r in rows] != [0, 1, 2]:
                raise ValueError("校准顺序或次数错误")
            for row in rows:
                if (set(row["arms"]) != set(arms)
                        or any((row[k] is None) != (phase == "101") for k in REFERENCES)):
                    raise ValueError("对照缺失或跨批引用")
                if len({row["arms"][a]["score"]["teacher"] for a in arms}) != 1:
                    raise ValueError("同批教师成绩不同")
            teachers[str(record["seed"])] = {a: summarize(rows, a, baseline) for a in arms}
            items.extend(rows)
        out[cell] = dict(teachers=teachers, total={a: summarize(items, a, baseline) for a in arms})
    return out


def intervals(differences, scores):
    # 每张图合并 12 次后才重采样。同一组图上的五个差值复用抽样。
    data = np.asarray(differences)
    if (data.shape != (1000, 5) or data.dtype.kind != "i"
            or np.any((data < -12) | (data > 12))):
        raise ValueError("逐图差值数量、类型或范围错误")
    totals = [scores["S"]["correct"]-scores[a]["correct"] for a in PAIRS]
    if data.sum(axis=0).tolist() != totals:
        raise ValueError("配对差与计数不符")
    rng = np.random.Generator(np.random.PCG64(0))
    values = np.empty((10000, 5))
    for start in range(0, 10000, 100):
        idx = rng.integers(0, 1000, size=(100, 1000))
        values[start:start+100] = data[idx].sum(axis=1)/120
    lo, hi = np.quantile(values, [.025, .975], axis=0, method="linear")
    return {"S-"+name: dict(pp=totals[i]/120, low=float(lo[i]), high=float(hi[i]))
            for i, name in enumerate(PAIRS)}


def decide(scores, phase, bounds):
    if phase not in ("100", "101"):
        raise ValueError("错误批次")
    digits, color = (scores[c]["total"] for c in SETS)
    by_teacher = scores[SETS[1]]["teachers"]
    s, d = color["S"]["correct"], digits["S"]["correct"]
    prior = OLD if phase == "100" else {c: scores[c]["total"]["M"]["correct"] for c in SETS}
    improved = [k for k, t in by_teacher.items() if t["S"]["correct"] > t["A"]["correct"]]
    checks = dict(color_floor=s >= prior[SETS[1]]+360, gain=s-color["A"]["correct"] >= 600,
                  agreement=color["S"]["matches"] > color["A"]["matches"],
                  teachers=len(improved) >= 3, against_H=s-color["H"]["correct"] >= 120,
                  paired_H=bounds["S-H"]["low"] > 0, digits_A=d >= digits["A"]["correct"]-120,
                  digits_floor=d >= prior[SETS[0]]-120)
    ratios = {}
    for arm in ("A", "H"):
        values = {}
        for seed in SEEDS:
            t = by_teacher[str(seed)]
            sn, den = (t[a]["centered_error"] for a in ("S", arm))
            if not (0 < den < math.inf and 0 <= sn < math.inf and math.isfinite(sn/den)):
                raise ValueError("调试批分差误差的比值无效")
            values[str(seed)] = sn/den
        ratios[arm] = dict(by_teacher=values, mean=mean(values.values()),
                           improved=sum(v < 1 for v in values.values()))
        checks["mean_"+arm] = ratios[arm]["mean"] < 1
        checks["teachers_"+arm] = ratios[arm]["improved"] >= 3
    delta_e = {k: t["S"]["correct"]-t["E"]["correct"] for k, t in by_teacher.items()}
    return dict(checks=checks, ratios=ratios, improved=improved, passed=all(checks.values()),
                reference_M=prior, delta_E=delta_e,
                centering=s-color["E"]["correct"] >= 120 and bounds["S-E"]["low"] > 0)


def assess(records, phase, differences):
    scores = collect(records, phase)
    if set(differences) != set(SETS):
        raise ValueError("配对数据不全")
    bounds = {c: intervals(differences[c], scores[c]["total"]) for c in SETS}
    verdict = decide(scores, phase, bounds[SETS[1]])
    alternatives = {}
    if phase == "100":
        for ref in REFERENCES:
            other = collect(records, phase, ref)
            alternatives[ref] = dict(verdict=decide(other, phase, bounds[SETS[1]]),
                                     baseline={c: v["total"]["A"] for c, v in other.items()})
        for ref, expected in (("archive", [8952, 4470]), ("receiver", [8954, 4473])):
            if [alternatives[ref]["baseline"][c]["correct"] for c in SETS] != expected:
                raise ValueError("历史 A 计数不符")
    stable = all(item["verdict"]["checks"] == verdict["checks"] for item in alternatives.values())
    return dict(phase=phase, scores=scores, intervals=bounds, verdict=verdict,
                alternatives=alternatives, stable=stable,
                trigger=phase == "100" and stable and verdict["passed"])
