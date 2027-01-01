"""05h 每个独立批次贡献一个差值，批次内的两次神经模型确认先平均。"""
from statistics import mean, stdev
import math

import numpy as np
from scipy.stats import t as student, ttest_rel

from synrace.metrics import holm
from .design import ALL, BATCHES, NEURAL, check, jobs, uid

GINS, PEERS = ALL[:2], ALL[2:]


def summarize_pair(first, second):
    x, y = np.asarray(first), np.asarray(second)
    check(x.shape == y.shape == (64,), "independent batches needed")
    d = x-y
    delta, se = float(d.mean()), float(d.std(ddof=1)/8)
    h = float(student.ppf(.975, 63))*se
    p = float(student.sf(delta/se, 63)) if se else (.5 if delta == 0 else float(delta < 0))
    return dict(gap=delta, lower=delta-h, upper=delta+h, se=se, p=p,
                wins=int((d > 0).sum()), ties=int((d == 0).sum()), losses=int((d < 0).sum()))


def analyze(scores, flags):
    check(set(scores) == {uid(k) for k in jobs("predict")} and set(flags) == set(ALL),
          "all ten methods")
    for k, value in scores.items():
        check(type(value) is str and len(value) == 256 and set(value) <= set("012"), "hit counts")
        if k.split("/")[1] in ("tree", "svm"):
            check(value == "1"*256, "balanced negative controls")
    rows = {}
    for a in ALL:
        ids = ["c0", "c1"] if a in NEURAL else ["fixed"]
        x = np.array([[[int(z) for z in scores[uid((b, a, r))]] for r in ids] for b in BATCHES])
        single, whole = x.mean((1, 2))/2, (x == 2).mean((1, 2))
        rows[a] = dict(accuracy=float(single.mean()), pair=float(whole.mean()),
                       sd=float(single.std(ddof=1)), singles=single.tolist(), pairs=whole.tolist(),
                       limits=flags[a])
    for a, row in rows.items():
        row["rank"] = 1+sum(r["accuracy"] > row["accuracy"] for r in rows.values())
        row["first"] = sum(row["singles"][j] == max(r["singles"][j] for r in rows.values())
                           for j in BATCHES)
        row["sole"] = sum(row["singles"][j] > max(rows[b]["singles"][j] for b in ALL if a != b)
                          for j in BATCHES)
    claims = {}
    for a in GINS:
        tests = {p: dict(**summarize_pair(rows[a]["singles"], rows[p]["singles"]),
                         pair_gap=rows[a]["pair"]-rows[p]["pair"]) for p in PEERS}
        claims[a] = dict(tests=tests, p=max(t["p"] for t in tests.values()),
                         min_gap=min(t["gap"] for t in tests.values()),
                         min_pair_gap=min(t["pair_gap"] for t in tests.values()),
                         min_lower=min(t["lower"] for t in tests.values()),
                         restricted=[k for k in (a, *PEERS) if flags[k]["limited"]])
    adjusted = holm({a: c["p"] for a, c in claims.items()})
    for a, c in claims.items():
        c["holm"] = adjusted[a]
        tests = dict(gap=c["min_gap"] >= .02, whole=c["min_pair_gap"] > 0,
                     interval=c["min_lower"] > 0, holm=c["holm"] <= .05,
                     unrestricted=not c["restricted"])
        c["failed"] = [k for k, ok in tests.items() if not ok]
        c["passes"] = all(tests.values())
    return dict(batches=64, scored_models=1024, results=rows, claims=claims,
                first=[a for a in ALL if rows[a]["rank"] == 1],
                epsilon_vs_zero=summarize_pair(rows["gineps"]["singles"], rows["gin0"]["singles"]),
                passed=[a for a in GINS if claims[a]["passes"]])


def crosscheck(scores, flags, report):
    # 直接在字符串上计数，不依赖主计算的三维数组。核对每个批次和总体顺序。
    one, both, rawp, eligible = {}, {}, {}, {}
    for a in ALL:
        x, y = [], []
        for b in BATCHES:
            parts = [z for k, z in scores.items() if k.startswith(f"{b}/{a}/")]
            check(len(parts) == 1+int(a in NEURAL), "per-batch confirmations")
            z = "".join(parts)
            x.append((z.count("1")+2*z.count("2"))/(2*len(z)))
            y.append(z.count("2")/len(z))
        row = report["results"][a]
        check(x == row["singles"] and y == row["pairs"] and mean(x) == row["accuracy"]
              and mean(y) == row["pair"] and abs(stdev(x)-row["sd"]) < 1e-12, "averages")
        one[a], both[a] = x, y
    for a in ALL:
        better = [mean(x) > mean(one[a]) for x in one.values()]
        maximum = [max(one[k][i] for k in ALL if k != a) for i in BATCHES]
        row = report["results"][a]
        check(row["rank"] == 1+sum(better)
              and row["first"] == sum(v >= maximum[i] for i, v in enumerate(one[a]))
              and row["sole"] == sum(v > maximum[i] for i, v in enumerate(one[a])), "ranking")
    for a in GINS:
        rawp[a] = 0.
        eligible[a] = not flags[a]["limited"]
        for b in PEERS:
            x, y = one[a], one[b]
            d = [i-j for i, j in zip(x, y, strict=True)]
            gap = mean(d)
            if min(d) != max(d):
                stat = ttest_rel(x, y)
                lo, hi = map(float, stat.confidence_interval())
                p = float(ttest_rel(x, y, alternative="greater").pvalue)
            else:
                lo = hi = gap
                p = 0. if gap > 0 else 1. if gap < 0 else .5
            pair = mean(both[a])-mean(both[b])
            test = report["claims"][a]["tests"][b]
            check(all(math.isclose(test[k], v, rel_tol=1e-10, abs_tol=1e-12)
                      for k, v in dict(gap=gap, lower=lo, upper=hi, p=p, pair_gap=pair).items())
                  and test["wins"] == sum(v > 0 for v in d)
                  and test["ties"] == d.count(0) and test["losses"] == sum(v < 0 for v in d),
                  "paired comparison")
            rawp[a] = max(rawp[a], p)
            eligible[a] &= gap >= .02 and pair > 0 and lo > 0 and not flags[b]["limited"]
    ok = []
    for a in GINS:
        adj = min(1., max(2*min(rawp.values()), rawp[a]))
        passes = eligible[a] and adj <= .05
        claim = report["claims"][a]
        check(abs(adj-claim["holm"]) < 1e-10 and passes == claim["passes"], "decision")
        if passes:
            ok.append(a)
    check(report["passed"] == ok, "final decision")
    return dict(batches=64, rankings=10, batch_means=640, comparisons=16, verified=True,
                passed=ok)
