"""03f 原数、四位教师、同图抽样与所有分界。"""
from copy import deepcopy

import numpy as np
import pytest

from gnn2snn.convert.output_metrics import PAIRS
from gnn2snn.convert.output_search import ARMS
from gnn2snn.output_gate import SEEDS, SETS, assess, collect, decide, intervals


def mock_scores(phase):
    def fake(correct, matches=5000, ce=.5):
        return dict(correct=correct, matches=matches, centered_error=ce)

    delta = 0 if phase == "100" else -360
    d = {"A": fake(10565+delta), "M": fake(10565+delta), "S": fake(10445+delta)}
    c = {"A": fake(4959+delta), "M": fake(5199+delta), "S": fake(5559+delta, 5001, .4),
         "H": fake(5439+delta), "E": fake(5439+delta)}
    teachers = {str(k): deepcopy(c) for k in SEEDS}
    data = {SETS[0]: dict(total=d), SETS[1]: dict(total=c, teachers=teachers)}
    return data, {"S-H": {"low": .000001}, "S-E": {"low": .000001}}


@pytest.mark.parametrize("phase", ["100", "101"])
@pytest.mark.parametrize("cell,arm,field,step,check", [
    (1, "S", "correct", -1, "color_floor"), (1, "A", "correct", 1, "gain"),
    (1, "S", "matches", -1, "agreement"), (1, "H", "correct", 1, "against_H"),
    (0, "A", "correct", 1, "digits_A"), (0, "S", "correct", -1, "digits_floor"),
])
def test_inclusive_and_single_count_miss(phase, cell, arm, field, step, check):
    data, ci = mock_scores(phase)
    verdict = decide(data, phase, ci)
    assert verdict["passed"] and verdict["centering"]
    data[SETS[cell]]["total"][arm][field] += step
    verdict = decide(data, phase, ci)
    assert not verdict["passed"] and not verdict["checks"][check]


@pytest.mark.parametrize("phase", ["100", "101"])
def test_strict_paired_teacher_and_explanation(phase):
    data, ci = mock_scores(phase)
    color = data[SETS[1]]
    ci["S-H"]["low"] = 0.
    assert not decide(data, phase, ci)["checks"]["paired_H"]
    ci["S-H"]["low"] = .0001
    ci["S-E"]["low"] = 0.
    res = decide(data, phase, ci)
    assert res["passed"] and not res["centering"]
    ci["S-E"]["low"] = 1e-9
    color["total"]["E"]["correct"] += 1
    assert not decide(data, phase, ci)["centering"]
    v = color["teachers"]
    v["41"]["A"]["correct"] = v["41"]["S"]["correct"]
    assert decide(data, phase, ci)["passed"]
    v["95"]["A"]["correct"] = v["95"]["S"]["correct"]
    assert not decide(data, phase, ci)["checks"]["teachers"]


@pytest.mark.parametrize("control", ["A", "H"])
def test_strict_means_and_individual_ratios(control):
    data, bounds = mock_scores("100")
    rows = list(data[SETS[1]]["teachers"].values())
    for i, r in enumerate(rows):
        r[control]["centered_error"] = 1
        r["S"]["centered_error"] = [.5, .5, .5, 2.5][i]
    out = decide(data, "100", bounds)
    assert out["ratios"][control]["mean"] == 1
    assert out["checks"]["teachers_"+control] and not out["checks"]["mean_"+control]
    rows[3]["S"]["centered_error"] = 1.
    assert decide(data, "100", bounds)["checks"]["mean_"+control]
    rows[2]["S"]["centered_error"] = 1.
    assert not decide(data, "100", bounds)["checks"]["teachers_"+control]
    rows[3][control]["centered_error"] = 0.
    with pytest.raises(ValueError, match="比值"):
        decide(data, "100", bounds)


def synthetic():
    def score(total, i, ce):
        count = total//12 + int(i < total % 12)
        return dict(correct=count, teacher=900, matches=count, error=.5, centered_error=ce,
                    accuracy=count/10, agreement=count/1000, drop=90-count/10)

    data, diffs = [], {}
    for n, cell in enumerate(SETS):
        s, a, h = [(10445, 8952, 10000), (5559, 4470, 5439)][n]
        diffs[cell] = np.array([[(s-x)//1000+int(j < (s-x) % 1000)
                                for x in (a, h, h, h, h)] for j in range(1000)], dtype=np.int16)
        for i, seed in enumerate(SEEDS):
            rows = []
            for c in range(3):
                j = i*3+c
                arms = {k: dict(score=score({"A": a, "S": s}.get(k, h), j,
                                           .3 if k == "S" else .5)) for k in ARMS}
                rows.append(dict(c=c, arms=arms, archive=score(a, j, .5),
                                 legacy_offset=score(a, j, .5), receiver=score(a+2+n, j, .5)))
            data.append(dict(phase="100", cell=cell, seed=seed, rows=rows))
    return data, diffs


def test_aggregate_pairs_and_instability():
    records, diffs = synthetic()
    r = assess(records, "100", diffs)
    assert r["trigger"] and r["stable"]
    assert r["intervals"][SETS[1]]["S-H"]["pp"] == 1
    assert r["intervals"][SETS[1]]["S-H"]["low"] > 0
    assert r["intervals"][SETS[1]]["S-H"] == r["intervals"][SETS[1]]["S-E"]
    assert list(r["intervals"][SETS[0]]) == ["S-"+k for k in PAIRS]
    for rec in records[4:]:
        for row in rec["rows"]:
            row["legacy_offset"]["centered_error"] = .3
    alt = assess(records, "100", diffs)
    assert alt["verdict"]["passed"] and not alt["stable"] and not alt["trigger"]
    assert not alt["alternatives"]["legacy_offset"]["verdict"]["checks"]["mean_A"]


def test_phase_mixing_and_ratio_of_means():
    records, diffs = synthetic()
    for row, ce in zip(records[4]["rows"], [.1, .2, .9], strict=True):
        row["arms"]["A"]["score"]["centered_error"] = ce
    totals = collect(records, "100")
    ratio = decide(totals, "100", mock_scores("100")[1])["ratios"]["A"]["by_teacher"]["41"]
    assert ratio == pytest.approx(.75)
    for invalid in (records[:-1], records[::-1], [dict(records[0], phase="101"), *records[1:]]):
        with pytest.raises(ValueError):
            collect(invalid, "100")
    with pytest.raises(ValueError):
        collect(records, "101")
    del records[0]["rows"][1]["arms"]["Sa"]
    with pytest.raises(ValueError):
        collect(records, "100")
    for data in (diffs[SETS[0]].astype(float), np.zeros((1000, 5), dtype=int),
                 np.full((1000, 5), -13), np.zeros((1000, 6), dtype=int)):
        with pytest.raises(ValueError):
            intervals(data, totals[SETS[0]]["total"])
