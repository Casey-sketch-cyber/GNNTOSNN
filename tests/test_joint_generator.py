"""使用与正式任务不同的种子，检查恢复、交换和输入信号。"""
import random
import pytest

from jointcount.audit import pair, recover, signature
from jointcount.generate import centers, graph, qualifies, switches
from jointcount.prepare import build_task
from jointcount.spec import SPLITS, STRATA, TASKS


@pytest.mark.parametrize("task", TASKS)
def test_all_switches(task):
    for c in range(4, 12):
        for s in (0, 1):
            for p, n in switches(task, c, s):
                assert signature(p) == signature(n)
                assert sum(qualifies(task, row) for row in p)-sum(
                    qualifies(task, row) for row in n) == 1
                assert all(0 <= r <= c and 0 <= g <= c for _, r, g in p+n)


@pytest.mark.parametrize("task", TASKS)
def test_separation(task):
    dev = build_task(task, None, dict.fromkeys(SPLITS, 12), 893001)
    assert dev["distinct"] == 120
    assert all(r["identical_rounded_features"] == 12 for r in dev["checks"].values())


@pytest.mark.parametrize("task", TASKS)
def test_tamper(task):
    rng = random.Random(3091)
    for s in STRATA:
        p, n = centers(rng, task, "train", s)
        left, right = graph(rng, task, p), graph(rng, task, n)
        with pytest.raises(ValueError):
            pair(task, "train", right, left, s[0])
        with pytest.raises(ValueError):
            recover(task, "train", dict(left, edges=left["edges"][:-1]))
        with pytest.raises(ValueError):
            recover(task, "capacity", left)
        with pytest.raises(ValueError):
            recover(task, "train", dict(left, x=[4]+left["x"][1:]))
