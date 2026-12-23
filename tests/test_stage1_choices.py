"""跨轮算术复核。遍历小例并另算比率最优性的证据，全程不加载图。"""
from fractions import Fraction
from itertools import product
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1]/"scripts"))
    import audit_stage1_choices
    return audit_stage1_choices


def test_ratio_of_sums_matches_enumeration(audit):
    # 第一行逐项比值最小的组合不一定使全表比值最小。
    cases = [
        [[(1, 0, 1), (100, 1, 99)], [(100, 99, 100)]],
        [[(1, 4, 1), (3, 5, 3)], [(1, 2, 1), (5, 6, 5)]],
        [[(3, 1, 3), (5, 3, 4), (7, 4, 7)], [(2, 1, 2), (12, 10, 12)], [(5, 1, 6), (9, 2, 8)]],
        [[(2, 2, 2)], [(2, 2, 2)]],
    ]
    for rows in cases:
        def gain(selected):
            return 100*(1-Fraction(sum(t[1] for t in selected), sum(t[0] for t in selected)))
        best = audit.upper(rows)
        assert best["degree"] == max(gain(selection) for selection in product(*rows))
        chosen = [row[i] for i, row in zip(best["indices"], rows, strict=True)]
        assert gain(chosen) == best["degree"]
    assert audit.upper(cases[0])["indices"] == [1, 0]


def test_invalid_rows_are_not_ignored(audit):
    for values in ([], [[]], [[(0, 1, 1)]], [[(1, -1, 1)]], [[(1, 1, -1)]]):
        with pytest.raises(ValueError):
            audit.upper(values)
    with pytest.raises(ValueError):
        audit.count(dict(accuracy=42.925))
    with pytest.raises(ValueError):
        audit.count(dict(accuracy=43.4, correct=435))


def test_all_archived_triplets_and_counts(audit):
    result = audit.audit()
    assert result["training"]["mnist-sp"]["best_correct"] == [9345, 10279, 10379, 10464, 10709, 10872]
    assert result["training"]["cifar10-sp"]["best_correct"] == [4721, 5072, 5108, 5213, 5426, 5478]
    assert float(result["validation_mean"]["gin"]["4"]["degree"]) == pytest.approx(7.887967099)
    assert float(result["training_limits"]["matched5"]) == pytest.approx(17.08022579636)
    assert float(result["training_limits"]["expanded7"]) == pytest.approx(17.20977402784)
    v = result["training"]["cifar10-sp"]["timing"]
    assert v["delays"] == [2, 11, 11, 10, 12, 11, 11]
    assert (v["max_delay"], v["advance"]) == (51, 1)
    assert v["A"]["pooled_over"] > v["A"]["pooled_under"]
    assert v["V"]["pooled_over"] < v["V"]["pooled_under"]
    assert v["V"]["mean_over"] > v["V"]["mean_under"]
    for dataset in audit.DATA:
        info = result["training"][dataset]
        assert info["best_correct"][-1] == info["including_repeats"]
        rows = [z for s in audit.SEEDS for _, z in audit.records(dataset, s)]
        for n, key in ((4, "matched4"), (5, "matched5"), (7, "expanded7")):
            item = result["training"][dataset][key]
            c, d = item["channel"], item["grouped"]
            # 对任意组合都有 sum(D_i*C - C_i*D) >= 0，且最优组合达到等号。
            assert sum(min(y*c-x*d for x, y, _ in row[:n]) for row in rows) == 0
            assert item["degree"] == 100*(1-d/c)


def test_reject_missing_provenance_and_changed_sources(audit, monkeypatch):
    read = audit.read
    for key, filename in (("previous_sha256", "if-threshold/100/"), ("node_sha256", "receiver-timing/100/"),
                          ("calibration_sha256", "output-calibration/100/"),
                          ("indices_sha256", "static-bias/100/"), ("commit", "attribution/debug/")):
        def different(path):
            row = read(path)
            if str(path).startswith(filename):
                row[key] = "bad"
            return row
        monkeypatch.setattr(audit, "read", different)
        with pytest.raises(ValueError):
            list(audit.records("mnist-sp", 41))

    def edited(path):
        row = read(path)
        if str(path).startswith("output-calibration/100/"):
            row["rows"][1]["receiver"]["correct"] += 1
        return row
    monkeypatch.setattr(audit, "read", edited)
    with pytest.raises(ValueError):
        list(audit.records("cifar10-sp", 41))


def test_scalar_examples():
    # 核对讨论稿中的三个反例。仅算电位，不读任何网络。
    for pulses, expected in (
        ({1: 1, 2: -1}, (1, 0, 0, 2)),
        ({15: 1, 16: -1}, (1, 1, 0, 2)),
        ({12: 1, 13: 1, 14: -2, 16: 2}, (2, 2, 1, 5)),
    ):
        counts = []
        for k, signed in ((0, False), (2, False), (0, True)):
            v = Fraction(1, 2)-k
            net = cost = 0
            for step in range(1, 17):
                v += pulses.get(step, 0)+Fraction(k, 16)
                event = int(v >= 1)-int(signed and v < 0 and net > 0)
                v -= event
                net += event
                cost += abs(event)
            counts.append(net)
            if signed:
                counts.append(cost)
        assert tuple(counts) == expected


def test_baseline_gap_for_all_reachable_states():
    # 两个计数状态分别由初值 0 和 k 开始。H 大于 m 的所有取值产生相同的更新。
    for steps in (4, 8, 16):
        for k in range(steps):
            states = {(0, k, 0)}
            for step in range(1, steps+1):
                baseline = (2*step*k+steps)//(2*steps)
                after = set()
                for p, m, c in states:
                    for h in range(baseline, m+2):
                        pp, mm = p+int(h > p), m+int(h > m)
                        cc = c+int(p < h <= m)
                        assert baseline <= pp <= mm
                        assert mm-pp == k-cc <= m-p
                        after.add((pp, mm, cc))
                states = after
            assert all(0 <= p-k <= m-k for p, m, _ in states)


def test_full_scale_and_signed_tracking():
    for width, target in ((Fraction(1), Fraction(7, 8)), (Fraction(8, 7), Fraction(1))):
        v, n = -3*width/2, 0
        for _ in range(16):
            v += 1+width/8
            event = int(v >= width)
            v -= width*event
            n += event
        assert n == 14 and n*width/16 == target
    # 半档取整向上。复位前电位为 U+1/2-c；检查负电流、零边缘及饱和。
    for c in range(16):
        for ticks in range(-16, 161):
            u = Fraction(ticks, 8)
            v = u+Fraction(1, 2)-c
            q = min(16, max(0, (ticks+4)//8))
            assert int(v >= 1)-int(v < 0 and c > 0) == int(q > c)-int(q < c)
