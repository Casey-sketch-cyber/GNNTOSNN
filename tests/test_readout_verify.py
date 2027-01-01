"""04o 第二实现的交叉核对。模型分数均为合成，用少量重抽覆盖尾批。"""
from copy import deepcopy
import sys

import numpy as np
import pytest
from conftest import ROOT
from test_readout_held import fake_evaluation
from test_readout_stats import experiment

sys.path.insert(0, str(ROOT/"scripts"))

import readout_recount as reader
import readout_results as result
import readout_stats as stats
from readout_verify import verify


@pytest.mark.parametrize("extra", [False, True])
def test_direct_cross_and_policy(extra):
    groups, counts, hits, measured = experiment(extra)
    rng = np.random.default_rng(319)
    for i, (tag, a) in enumerate(hits.items()):
        v = rng.random(a.shape) < .55 + .01*i
        hits[tag] = v.astype(np.int8)
        counts[tag]["w"] = v.sum(axis=1)
    counts["RO*"]["r"][:] = 6000
    counts["IL*"]["r"][:] = 18600
    counts["P"]["r"][:] = 19000
    measured[0]["edge_counts"][2] = [1000, 0, 0, 0, 0]
    table = {k: np.stack([v[z] for z in "rvw"], axis=1) for k, v in counts.items()}
    report = dict(aliases=groups, **stats.calculate(groups, counts, hits, measured, draws=141))
    checked = verify(report, hits, table, measured, draws=141)
    assert checked["descriptive"] == 28 and checked["components"] == 5
    assert checked["n"] == (16 if extra else 8)
    for key, field in (("tests", "welch"), ("descriptive", "crossed")):
        fake = deepcopy(report)
        fake[key][0][field]["nominal"][1] += .00001
        with pytest.raises(AssertionError):
            verify(fake, hits, table, measured, draws=141)
    report["gates"]["synchrony"]["passed"] = True
    with pytest.raises(ValueError, match="合取"):
        verify(report, hits, table, measured, draws=141)


@pytest.mark.parametrize("same", [True, False])
def test_sealed_files_and_aliases(tmp_path, monkeypatch, same):
    fit, probe, folder, jobs = fake_evaluation(tmp_path, monkeypatch, same=same)
    monkeypatch.setattr(result, "TRAIN", "a"*40)
    report = result.compute(tmp_path, draws=137)
    checks = reader.recount(tmp_path, report, draws=137)
    assert checks["models"] == (96 if same else 144)
    assert checks["aliases_skipped"] == (5 if same else 0)
    assert checks["bitmaps"] == len(jobs)+112 and checks["n"] == 16
    assert checks["seal"] == report["seal"]
    report["groups"]["RL*"]["seeds"][0] += 1
    with pytest.raises(ValueError, match="确认配方"):
        reader.from_files(tmp_path, report)
    report["groups"]["RL*"]["seeds"][0] -= 1
    report["screen"]["IL"]["selected"][1] = 3
    with pytest.raises(ValueError, match="入选"):
        reader.from_files(tmp_path, report)
    (folder/"opened"/(jobs[0].key+".json")).write_bytes(b"{}")
    with pytest.raises(ValueError, match="来源摘要"):
        reader.from_files(tmp_path, report)


def test_bitmap_order_and_penalty():
    assert reader.decode({"bitmap": "05"+"00"*624, "correct": 2})[:4] == [1, 0, 1, 0]
    with pytest.raises(ValueError):
        reader.decode({"bitmap": "01"+"00"*624, "correct": 2})
    with pytest.raises(ValueError):
        reader.decode({"bitmap": "00"*624, "correct": 0})
    rows = [{"ridge": {"B": dict(train=0, val=0, penalties=reader.PENALTIES, features=3796,
                     selected=.01, used=2000, correct=[9, 10, 10, 9, 9, 1])}}]
    p = dict(grid=reader.PENALTIES, features=3796, selected=[.01], used=[2000], low=0,
             high=0, inner_correct=[[9, 10, 10, 9, 9, 1]])
    assert reader.check_penalty("B", {"penalty": p}, rows) == [[0], [0]]
    p["selected"] = [.001]
    with pytest.raises(ValueError, match="岭选择"):
        reader.check_penalty("B", {"penalty": p}, rows)
