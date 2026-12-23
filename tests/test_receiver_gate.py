"""用边界上下各一次的合成计数检查全部停止条件。"""
import copy

import numpy as np
import pytest

from gnn2snn.convert.receiver_timing import ARMS, SITES
from gnn2snn.receiver_gate import CASES, SETS, assess, decide, intervals, summarize_all


def threshold():
    t = {k: {"total": {a: {"correct": 4800, "matches": 6000, "final_sse": 100} for a in ARMS},
             "teachers": {str(s): {"A": dict(correct=100), "J": dict(correct=100+(s != 35))}
                          for s in (41, 95, 12, 35)}} for k in SETS}
    m, c = [t[k]["total"] for k in SETS]
    m["J"]["correct"] = 4680
    c["A"]["correct"] = 4884
    c["J"].update(correct=5484, matches=6001, final_sse=99)
    c["M"]["correct"] = c["R"]["correct"] = 5364
    return t


def test_exact_boundaries():
    t = threshold()
    assert decide(t, "100")["passed"] and decide(t, "101")["passed"]
    for cell, arm, name, delta in [(1, "A", "correct", 1), (0, "J", "correct", -1),
                                   (1, "M", "correct", 1), (1, "R", "correct", 1),
                                   (1, "J", "matches", -1), (1, "A", "final_sse", -1)]:
        u = copy.deepcopy(t)
        u[SETS[cell]]["total"][arm][name] += delta
        assert not decide(u, "100")["passed"] and not decide(u, "101")["passed"]
    t[SETS[1]]["teachers"]["41"]["J"]["correct"] = 100
    assert not decide(t, "100")["passed"]
    t = threshold()
    for a in ARMS:
        t[SETS[1]]["total"][a]["correct"] -= 1
    assert not decide(t, "100")["passed"] and decide(t, "101")["passed"]
    with pytest.raises(ValueError):
        decide(t, "test")


def score(i):
    return dict(correct=i, teacher=800, matches=i, accuracy=i/10, drop=(800-i)/10,
                agreement=i/1000, error=.25, centered_error=.22)


def records():
    out = []
    for j, (cell, seed) in enumerate(CASES):
        rows = []
        for c in range(3):
            v = 746 if j < 4 else 372 + c%2 + (c == 2 and j < 6)
            arms = {}
            for a, i in zip(ARMS, [v, v+10, v+20, v+100], strict=True):
                layers = {k: dict(positions=200, final_sse=12-int(a == "J")) for k in SITES}
                arms[a] = dict(score=score(i), layers=layers)
            rows.append(dict(c=c, archive=score(v), legacy_offset=score(v), arms=arms))
        out.append(dict(cell=cell, seed=seed, rows=rows, phase="100"))
    return out


def test_fail_closed_and_seven_site_only():
    data = records()
    gate = assess(data, "100")
    assert gate["trigger"] and gate["stable"]
    for r in data:
        for row in r["rows"]:
            row["arms"]["J"]["layers"][SITES[0]]["final_sse"] = 2000
    assert assess(data, "100") == gate
    data[4]["rows"][0]["legacy_offset"] = score(700)
    assert not assess(data, "100")["stable"] and not assess(data, "100")["trigger"]
    for bad in [data[:-1], data[::-1], data[:1]*8]:
        with pytest.raises(ValueError):
            summarize_all(bad)
    data[0]["rows"][0]["arms"]["R"]["layers"][SITES[-1]]["positions"] += 1
    with pytest.raises(ValueError):
        assess(data, "100")


def test_paired_bootstrap():
    differences = np.asarray([[1, -1, 0]] * 500 + [[-1, 1, 0]]*500)
    same = {k: dict(correct=6000) for k in ARMS}
    result = intervals(differences, same)
    assert result["J-R"] == dict(low=0, high=0, pp=0)
    assert result["J-A"]["low"] < 0 < result["J-A"]["high"]
    assert result["J-A"]["low"] == -result["J-M"]["high"]
    for bad in [differences[:500], differences+1, differences*13, differences.astype(float)]:
        with pytest.raises(ValueError):
            intervals(bad, same)
