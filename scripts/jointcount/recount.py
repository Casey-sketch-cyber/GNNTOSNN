"""独立用整数计数和按位移位复核单图、整对、模型名次、区间和全部合取主张。"""
from itertools import product
import math
from statistics import mean, variance

from scipy.stats import t

from synrace.common import check
from .spec import ALL, HELD, TASKS


def raw_rows(raw, task, size, split, alg):
    neural = alg in ALL[:6]
    result = []
    total = both = num = 0
    for b in (list(range(8)) if size == "small" else [8]):
        rows = []
        for j in range((5 if b == 8 else 2) if neural else 1):
            code = f"c{j}" if neural else "fixed"
            n = int.from_bytes(bytes.fromhex(raw[f"{task}-{b}/{alg}/{code}"][split]), "little")
            four = [(n >> (2*i)) & 3 for i in range(256)]
            rows.append([z.bit_count() for z in four])
            total += n.bit_count()
            both += four.count(3)
            num += 1
        if b < 8:
            result.append([sum(x)/(2*len(rows)) for x in zip(*rows, strict=True)])
        else:
            result = [[v/2 for v in row] for row in (rows if neural else rows*5)]
    return result, total/(num*512), both/(num*256)


def recalc(a, b):
    rows = [[x-y for x, y in zip(i, j, strict=True)] for i, j in zip(a, b, strict=True)]
    left = [mean(row) for row in rows]
    right = [mean(column) for column in zip(*rows, strict=True)]
    parts = [variance(right[s:s+64]) for s in range(0, 256, 64)]
    u, v = variance(left)/len(rows), mean(parts)/256
    stdev = max(math.sqrt(u+v), 1/512)
    n = len(rows)-1
    df = (u+v)**2/(u*u/n+v*v/252) if u+v > 0 else n
    half = float(t.isf(.025, df))*stdev
    gap = mean(left)
    return gap, gap-half, gap+half, float(t.cdf(-gap/stdev, df))


def verify_scores(raw, final, constraints):
    probs, checks = {}, {}
    comparisons = 0
    for task, size, split in product(TASKS, ("small", "full"), HELD):
        name = "/".join((task, size, split))
        rows = {a: raw_rows(raw, task, size, split, a) for a in ALL}
        cell = final["cells"][name]
        for a, (matrix, score, pair) in rows.items():
            actual = cell["results"][a]
            check(actual["accuracy"] == score and actual["pair"] == pair
                  and actual["rank"] == 1+sum(r[1] > score for r in rows.values()), "raw counts")
        check(set(cell["first"]) == {a for a, r in rows.items()
                                     if r[1] == max(row[1] for row in rows.values())}, "winners")
        for a in ALL[:2]:
            key = f"{name}/{a}"
            claim = final["claims"][key]
            checks[key] = [not any(constraints[task+"/"+size][x]["limited"] for x in (a, *ALL[2:]))]
            probs[key] = 0.
            for b in ALL[2:]:
                delta, lo, hi, p = recalc(rows[a][0], rows[b][0])
                obs = claim["tests"][b]
                pair = rows[a][2]-rows[b][2]
                check(all(abs(obs[k]-val) < 1e-10 for k, val in
                          zip(("gap", "lower", "upper", "p", "pair_gap"),
                              (delta, lo, hi, p, pair), strict=True)), "contrast mismatch")
                probs[key] = max(probs[key], p)
                checks[key].append(delta >= .02 and lo > 0 and pair > 0)
                comparisons += 1
    passed = []
    for key, p in probs.items():
        # 按各不重复 p 的剩余项数重建 Holm，包括并列时的第一个序号。
        adj = min(1., max(q*sum(x >= q for x in probs.values())
                          for q in set(probs.values()) if q <= p))
        claim = final["claims"][key]
        check(abs(adj-claim["holm"]) < 1e-9 and
              claim["passes"] == (adj <= .05 and all(checks[key])), "Holm or gate")
        if claim["passes"]:
            passed.append(key)
    check(sorted(passed) == sorted(final["passed"]) and comparisons == 384, "coverage")
    return dict(cells=24, rankings=240, comparisons=comparisons, claim_count=len(checks),
                passed=sorted(passed), valid=True)
