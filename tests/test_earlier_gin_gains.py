"""历史核算的口径。只读历史 JSON，不打开图、模型或新的比较。"""
import sys

import pytest
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))
import earlier_gin_gains as old


def test_primary_table_is_reproducible():
    assert old.report() == old.NOTE.read_text(encoding="utf8")
    assert old.sign(18.75) == "+0.188"
    assert old.sign(-126.75) == "−1.268"


@pytest.mark.parametrize("ds,g4,c4,g8,c8,step_gap", [
    ("cifar10-sp", 364.5, 11.5, 668, 286, 15),
    ("mnist-sp", 18.75, -126.75, 34.5, -51, -66.5),
])
def test_compare_original_and_equal_numbers(ds, g4, c4, g8, c8, step_gap):
    g, c, s, t = [old.group(ds, key, steps) for steps in (4, 8) for key in ("gin", "gcn")]
    assert [x["old"] for x in (g, c, s, t)] == [g4, c4, g8, c8]
    assert list(g["by_id"]) == list(c["by_id"]) == [12, 35, 41, 95]
    assert list(s["by_id"]) == list(t["by_id"]) == [41, 95]
    assert (s["shared"] - g["shared"]) - (t["shared"] - c["shared"]) == step_gap
    if ds == "cifar10-sp":
        assert s["by_id"][41][0] - t["by_id"][41][0] == 172
        assert s["by_id"][95][0] - t["by_id"][95][0] == 845
        assert t["val"] == 299 and t["first"] == 211
        assert old.group(ds, "monet", 4)["old"] == -363
