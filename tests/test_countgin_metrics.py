"""外折指标反例。检出把训练号当独立折、先集成、按图池化和显示舍入后判定等错误。"""
import sys
from fractions import Fraction
from math import sqrt
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from countgin import metrics
from countgin.spec import ALL, CONFIRM, NETS, SCREEN, STRONG


def counts(scores, n=100):
    y = np.arange(n) % 2
    outputs = {}
    for m in ALL:
        runs = []
        for j in range(3 if m in NETS else 1):
            hit = scores.get(m, 70)
            correct = hit[j] if isinstance(hit, tuple) else hit
            pred = y.copy()
            pred[correct:] = 1-pred[correct:]
            runs.append(pred)
        outputs[m] = np.stack(runs)
    return metrics.grouped(y, np.arange(n), outputs, 2)


def training():
    rows = []
    for fold in range(10):
        for m in ALL:
            for seed, cfg in ([(SCREEN, c) for c in range(4)]+
                              ([(s, 0) for s in CONFIRM] if m in NETS else [])):
                rows.append({"method": m, "seed": seed, "config": cfg, "fold": fold,
                             "nt": 100, "nv": 10, "train_correct": 82, "v_correct": 7,
                             "majority": 50, "final": seed != SCREEN if m in NETS else cfg == 0,
                             "stopped": 50, "chosen": 20, "seconds": .5, "train_loss": .3,
                             "v_loss": .5, "parameters": 10, "old": [18, 33], "old_v": [7, .5]})
    return rows


def test_signature_and_class_weighting():
    pred = [0, 0, 1, 1]
    outputs = {m: np.tile(pred, (3 if m in NETS else 1, 1)) for m in ALL}
    cm = metrics.grouped(np.array([0, 0, 0, 1]), np.array([7, 8, 9, 9]), outputs, 2)
    row = cm["gind"][0]
    assert row["confusion"] == [[2, 1], [0, 1]]
    assert row["by_size"] == [[1, 2, 2], [2, 2, 1]]
    assert metrics.rates(row) == {"accuracy": 75, "balanced": Fraction(250, 3),
                                  "group": Fraction(250, 3)}
    assert [v["seed"] for v in cm["gind"]] == list(CONFIRM)
    assert len(cm["oa"]) == 1


def test_fold_weights_and_single_run_scores():
    a = counts({"gind": (50, 80, 80)})
    b = counts({"gind": (150, 180, 150)}, 200)
    _, table = metrics.aggregate([a, b]*5)
    entry = table["gind"]
    assert entry["accuracy"] == 75
    assert entry["folds"] == [70, 80]*5
    assert entry["seed_means"] == [62.5, 85., 77.5]
    assert entry["within_fold_sd"] == pytest.approx((sqrt(300)+sqrt(75))/2)


def test_interval_signs_and_correction():
    x = metrics.interval([Fraction(a) for a in (-1, 1, 0, 0, 0, 0, 0, 0, 0, 0)])
    assert x["positive"] == 1 and x["tied"] == 8
    assert x["lo"] == pytest.approx(-2.2621571628540993*sqrt(.225*2/9))
    assert x["hi"] == pytest.approx(-x["lo"])
    with pytest.raises(ValueError, match="十折"):
        metrics.interval([Fraction(1)]*9)


def test_close_threshold_uses_raw_value():
    a = counts({"gind": 72})
    b = counts({"gind": 72}, 101)
    for f, ok in (([a]*10, True), ([a]*9+[b], False)):
        r = metrics.evaluate(f, training(), True)
        assert r["paired"]["wl"]["pass"] is ok
        assert r["decision"]["strong"] is ok
    exact = metrics.evaluate([a]*10, training(), True)
    assert exact["decision"]["strong_pass"] == list(STRONG)
    assert exact["decision"]["top_by_mean"] == ["gind"]


def test_sufficient_switch_both_controls_and_uncertainty():
    a = counts({"gind": 75, "ginr": 76})
    w = counts({"gind": 75, "switch": 74})
    b = counts({"gind": 75, "meand": 95})
    out = metrics.evaluate([a]*9+[b], training(), True)
    assert out["decision"]["adjacency"] and not out["decision"]["sum"]
    assert out["decision"]["top_by_mean"] == ["ginr"]
    assert out["paired"]["meand"]["accuracy"]["mean"] == 2.5
    assert out["paired"]["meand"]["accuracy"]["lo"] < 0
    assert not metrics.evaluate([a]*10, training(), False)["decision"]["adjacency"]
    assert not metrics.evaluate([w]*10, training(), True)["decision"]["adjacency"]


@pytest.mark.parametrize("field,value", [("stopped", 200), ("train_correct", 52)])
def test_exact_training_flag(field, value):
    data = training()
    picked = [r for r in data if r["method"] == "meand" and r["final"]]
    for n in (14, 15):
        for r in picked[:n]:
            r[field] = value
        result = metrics.evaluate([counts({"gind": 75})]*10, data, True)
        assert result["decision"]["sum"] is (n == 14)
        assert result["decision"]["strong"] is (n == 14)
        assert result["decision"]["adjacency"]


def test_direction_and_duplicate_explanations():
    ranks = {"gin": 90, "gind": 91, "mean": 50, "meand": 90, "ginr": 91, "gindr": 90,
             "meanr": 80, "meandr": 89, "size": 73, "degree": 85, "local": 86}
    outputs = metrics.evaluate([counts(ranks)]*10, training(), True)
    expected = dict(plain_gap=40, explicit_gap=1, gap_reduction=39, gin_d=1, mean_d=40,
                    sum_plain_gap=11, sum_explicit_gap=1, sum_gap_reduction=10,
                    sum_gin_d=-1, sum_mean_d=9, readout_gin=1, readout_mean=30, readout_gind=-1,
                    readout_meand=-1, readout_plain_gap_change=-29, readout_explicit_gap_change=0,
                    degree_over_size=12, local_over_degree=1)
    assert {k: v["accuracy"]["mean"] for k, v in outputs["contrasts"].items()} == expected
    assert outputs["decision"]["top_by_mean"] == ["ginr", "gind"]


def test_old_choice_is_diagnostic_only():
    assert metrics.replay([[2, .5]]*200) == [1, 16]
    assert metrics.replay([[2, .5]]*15+[[2, .4]]*35) == [16, 31]
    assert metrics.replay([[i, .5] for i in range(200)]) == [100, 100]
    rows = training()
    for t in rows:
        if t["method"] == "gin" and t["config"] == 1 and t["fold"] < 3:
            t["old_v"] = [8, .6]
    info = metrics.diagnosis(rows)["gin"]
    assert info["selection"] == [10, 0, 0, 0]
    assert info["screen_changed"] == 3 and info["selected_later"] == 30


def test_unresolved_and_descriptive_are_distinct():
    rows = training()
    for r in rows:
        if r["method"] in ("mean", "meand") and r["final"]:
            r["train_correct"] = 51
    x = metrics.evaluate([counts({"gind": 80})]*10, rows, False)
    assert x["paired"]["gin"]["pass"] is None
    assert x["paired"]["mean"]["status"] == "descriptive"
    assert x["paired"]["meand"]["status"] == "unresolved"
    assert x["decision"]["status"] == dict(strong="unresolved", sum="unresolved",
                                            adjacency="unresolved")
    assert set(x["contrasts"]["gap_reduction"]["limited_methods"]) == {"mean", "meand"}
    y = metrics.evaluate([counts({"gind": 80, "ldp": 81})]*10, rows, True)
    assert y["decision"]["status"]["strong"] == "mixed"
