"""04o 判据边界、配对、重复编号消去和匿名归档复核。"""
import json
from fractions import Fraction
import shutil
import sys

import numpy as np
import pytest
from conftest import ROOT
from test_readout_held import fake_evaluation

sys.path.insert(0, str(ROOT/"scripts"))

from gin_study import content_hash
from readout_model import SEARCH, panel
from readout_ridge import LINEAR, NEIGHBOR
import readout_results as results
import readout_stats as stats


def measurements(n):
    return [dict(edge_counts=[[1000, 0, 0, 0, 0]]+[[1000, 100, 20, 14, 7]]*3,
                 rms=[[0., 0., 0.]]*4) for _ in range(n)]


def experiment(extra=True):
    specs = panel({k: [20, 1] for k in SEARCH}, extra)
    groups = {k: [j.key for j in jobs] for k, jobs in specs.items()}
    groups.update({k: [j.key+"/"+k for j in specs["IO0"]] for k in LINEAR+NEIGHBOR})
    values, bitmap = {}, {}
    for k, jobs in groups.items():
        n = len(jobs)
        m = 3150 if k in ("IL0", "IL*", "T") else 3000
        values[k] = dict(r=np.full(n, 21000), v=np.full(n, 3000), w=np.full(n, m))
        bitmap[k] = np.arange(5000)[None, :] < values[k]["w"][:, None]
    return groups, values, bitmap, measurements(len(groups["IO0"]))


def rewrite(values, h, k, w):
    values[k]["w"][:] = w
    h[k] = np.arange(5000)[None, :] < values[k]["w"][:, None]


def test_activity_threshold():
    m = measurements(16)
    for i, item in enumerate(m):
        item["edge_counts"][1][2] = 10 if i < 8 else 30
    row = stats.exchange(m, 16)
    assert row["identified"] and not row["layers"][0]["threshold_met"]
    assert row["layers"][0]["changes"]["count"]["median"] is None
    assert row["layers"][1]["changes"]["count"]["median"] == float(Fraction(1, 5))
    m[9]["edge_counts"][1][2] = 29
    assert not stats.exchange(m, 16)["identified"]
    m[9]["edge_counts"][1][2] = 30
    m[0]["edge_counts"][3] = [1000, 0, 0, 0, 0]
    assert not stats.exchange(m, 16)["identified"]


@pytest.mark.parametrize("extra", [True, False])
def test_primary_conjunction_and_matching(extra):
    groups, values, h, m = experiment(extra)
    report = stats.calculate(groups, values, h, m, draws=263)
    assert [t["seed"] for t in report["tests"]] == list(range(47101, 47106))
    assert all(g["passed"] for g in report["gates"].values())
    assert [r["delta"] for r in report["tests"]] == [3.]*5
    assert report["tests"][0]["sensitivity"]["points"] == [2.96, 3.04]
    assert report["tests"][0]["n"] == (16 if extra else 8)
    assert all(r["n"] == 8 for r in report["descriptive"])
    assert report["descriptive"][6]["delta"] == 3.
    rewrite(values, h, "RL*", 3150)
    m[0]["edge_counts"][2] = [1000, 0, 0, 0, 0]
    result = stats.calculate(groups, values, h, m, draws=129)
    assert result["tests"][2]["verdict"] == "实用相当"
    assert result["gates"]["readout"]["passed"] and not result["gates"]["relu"]["passed"]
    assert not result["gates"]["synchrony"]["passed"]
    assert all(r["verdict"] == "未定" and r["exchange_failed"] for r in result["tests"][3:])


def test_guard_and_flag_boundaries():
    groups, values, h, m = experiment()
    rewrite(values, h, "IL0", 3050)
    rewrite(values, h, "IL*", 2800)
    values["ZL0"]["r"][:] = 19500
    rewrite(values, h, "ZL0", 2952)
    values["RO0"]["r"][:] = 6000
    flags, sensitive = [stats.failure_flags(groups, values, radius) for radius in (0, 1)]
    assert not flags["ZL0"]["flags"] and sensitive["ZL0"]["flags"]
    assert flags["RO0"]["flags"] and not flags["RO*"]["flags"]
    assert flags["RO*"]["n"] == 8 and flags["IL*"]["n"] == 16
    test = stats.calculate(groups, values, h, m, draws=128)["tests"]
    assert test[0]["raw"] == "左侧领先" and test[0]["verdict"] == "未定"
    assert test[1]["verdict"] == "右侧领先"
    values["RO*"]["w"][0] -= 1
    with pytest.raises(ValueError):
        stats.calculate(groups, values, h, m, draws=128)


def test_independent_bootstrap_reference():
    groups, values, h, m = experiment()
    rng = np.random.default_rng(114)
    for k in ("IO0", "IL0"):
        h[k] = rng.random((16, 5000)) < .6
        values[k]["w"] = h[k].sum(1)
    stats.check_input(groups, values, h)
    out = stats.contrast("readout", ("IL0", "IO0"), groups, h,
                         *[stats.failure_flags(groups, values, j) for j in (0, 1)], True, 0, 133)
    rng = np.random.Generator(np.random.PCG64(47101))
    delta = h["IL0"].astype(int)-h["IO0"].astype(int)
    draws = []
    for size in (128, 5):
        rows = rng.integers(0, 16, (size, 16))
        graph = rng.integers(0, 5000, (size, 5000), dtype=np.int32)
        for r, c in zip(rows, graph, strict=True):
            draws.append(delta[np.ix_(r, c)].sum()/800)
    np.testing.assert_allclose(out["crossed"]["adjusted"],
                               np.quantile(draws, [.025/3, 1-.025/3]), atol=1.e-12)
    assert out["delta"] == int(delta.sum())/800


def test_end_to_end_archive(tmp_path, monkeypatch):
    base = tmp_path/"source"
    base.mkdir()
    fit, probe, folder, jobs = fake_evaluation(base, monkeypatch)
    names = results.records(base)
    assert len(jobs) == 96 and all(n.endswith(".json") for n in names)
    assert all("parameters/" not in n and "raw/" not in n and "models/" not in n for n in names)
    report = tmp_path/"anonymous"
    archive = report/"records"
    for key in names:
        dest = archive/key
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base/key, dest)
    receipt = dict(records=len(names), manifest=content_hash(names), seal=names["evaluation/seal.json"])
    (report/"receipt.json").write_text(json.dumps(receipt), encoding="utf8")
    monkeypatch.setattr(results, "REPORT", report)
    calc = results.compute
    monkeypatch.setattr(results, "compute", lambda r: calc(r, draws=129))
    result = results.archived()
    assert result["models"] == 96 and result["n"] == 16
    assert result["groups"]["IL*"]["alias"] == "IL0"
    assert result["groups"]["IL*"]["w"]["mean"] == 60.
    assert result["descriptive"][16]["shared"]
    assert result["groups"]["T"]["penalty"]["high"] == 16
    assert not any(r["passed"] for r in result["gates"].values())
    assert result["flags"]["IL*"]["inherited"] == "IL0"
    assert len(result["old"]["A"]["refit"]) == 2
    assert result["old"]["P"]["fixed_v"]["after_minus_before"] == -.4
    assert result["old"]["A"]["ridge"]["separate"]["penalty"]["features"] == 730
    assert len(json.dumps(result, allow_nan=False)) > 0
    (archive/"unexpected.json").write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="清单"):
        results.archived()


def test_absolute_uses_all_seeds_but_reference_uses_pairs():
    groups, values, h, m = experiment()
    x = values["RO*"]["r"]
    x[:8], x[8:] = 9000, 3000
    flags = stats.failure_flags(groups, values, 0)["RO*"]
    assert flags["low"] and flags["absolute_n"] == 16 and flags["n"] == 8
    assert stats.calculate(groups, values, h, m, draws=130)["tests"][1]["verdict"] == "未定"
    x[-1] += 1
    assert not stats.failure_flags(groups, values, 0)["RO*"]["flags"]
    x[:8], x[8:] = 5900, 8000
    assert not stats.failure_flags(groups, values, 0)["RO*"]["low"]
    values["RO*"]["v"][:8] = 2950
    flags = stats.failure_flags(groups, values, 0)["RO*"]
    assert not flags["low"] and flags["flags"] and flags["drop"]["v"] == 400


@pytest.mark.parametrize("early,late", [(6000, 18000), (9000, 3000)])
def test_alias_flag_inherited_or_full(early, late):
    groups, values, h, m = experiment()
    groups["RL*"][:8] = groups["RL0"]
    values["RL0"]["r"][:] = early
    values["RL*"]["r"][:8] = early
    values["RL*"]["r"][8:] = late
    out = stats.calculate(groups, values, h, m, draws=128)
    fixed, tuned = [out["flags"][key] for key in ("RL0", "RL*")]
    assert fixed["low"] != tuned["low"]
    assert tuned["flags"] and tuned["inherited"] == "RL0"
    assert not out["gates"]["relu"]["passed"] and out["tests"][2]["verdict"] == "未定"
