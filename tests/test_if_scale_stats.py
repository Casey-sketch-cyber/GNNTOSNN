"""04n 两条统计实现交叉核验。所有测试仅用合成记录与位图。"""
import copy
import sys

import numpy as np
import pytest
from conftest import ROOT
from test_if_scale_receipts import make_simulation

sys.path.insert(0, str(ROOT/"scripts"))

import if_scale_stats as stats
import if_scale_verify as independent
from if_scale_model import TAGS


def data():
    # 正确集合嵌套，便于构造远离区间判据的已知真值。
    names = {name: 2500 for name in TAGS}
    names.update({"gcn-X2": 3000, "gcn-X8": 3000, "gcn-P2": 3000,
                  "gcn-B": 2200, "gin-B": 2900})
    hits = {k: np.tile(np.arange(5000) < n, (8, 1)) for k, n in names.items()}
    counts = {k: dict(f=np.full(8, 21000, dtype=np.int64), v=np.full(8, 3000, dtype=np.int64),
                      u=m.sum(axis=1)) for k, m in hits.items()}
    return counts, hits


def test_conjunction_and_closed_path():
    values, hits = data()
    result = stats.calculate(values, hits, True, 257)
    assert result["tests"][0]["delta"] == 14.
    assert result["tests"][0]["sensitivity"]["points"] == [13.92, 14.08]
    assert result["tests"][0]["verdict"] == "左侧领先"
    assert result["tests"][1]["sensitivity"]["points"] == [9.96, 10.04]
    assert all(x["second_open"] and not x["all_three"] for x in result["gates"].values())
    assert result["tests"][4]["verdict"] == "实用相当"
    assert result["tests"][2]["sensitive_exploration"]
    assert all("verdict" not in x for x in result["tests"][9:])
    for part in (values, hits):
        part["gcn-P2"] = copy.deepcopy(part["gcn-P"])
        part["gcn-X8"] = copy.deepcopy(part["gcn-A"])
    final = stats.calculate(values, hits, True, 257)
    assert final["gates"]["gcn-X2"]["all_three"]
    assert not final["gates"]["gcn-X8"]["second_open"]
    assert all(rec["open"] is False for rec in final["tests"][6:9])
    assert final["tests"][2]["verdict"] == "实用相当"
    assert final["tests"][-1]["seed"] == 46032


def test_sensitive_impaired_and_bad_counts():
    values, hits = data()
    values["gcn-P8"]["f"] -= 1750
    values["gcn-P8"]["u"] -= 48
    hits["gcn-P8"][:, 2452:2500] = False
    assert not stats.flags(values, 0)
    assert stats.flags(values, 1) == {"gcn-P8": ["u"]}
    result = stats.calculate(values, hits, True, 257)
    assert result["tests"][5]["raw"] == "左侧领先"
    assert result["tests"][5]["verdict"] == "未定"
    values["gcn-P8"]["f"] += 1
    assert not stats.flags(values, 1)
    values["gcn-B"]["f"] -= 1750
    values["gcn-B"]["v"] -= 50
    assert stats.flags(values, 0) == {"gcn-B": ["v", "u"]}
    assert stats.calculate(values, hits, True, 257)["tests"][0]["verdict"] == "未定"
    with pytest.raises(ValueError, match="配方矩阵"):
        stats.calculate(values, hits, False, 128)
    values["gin-B"]["u"][0] -= 1
    with pytest.raises(ValueError, match="位图"):
        stats.calculate(values, hits, True, 128)


@pytest.mark.parametrize("with_g", [True, False])
def test_summary_and_crosscheck(tmp_path, with_g):
    commit = make_simulation(tmp_path, with_g)
    result = stats.compute(tmp_path, commit, 265)
    matrices, counts = independent.from_files(tmp_path, result)
    verified = independent.verify(result, matrices, counts, 265)
    assert verified["contrasts"] == (32 if with_g else 30)
    assert len(result["tests"]) == verified["contrasts"]
    result["tests"][0]["sensitivity"]["welch"][0] += .001
    with pytest.raises(AssertionError):
        independent.verify(result, matrices, counts, 265)
