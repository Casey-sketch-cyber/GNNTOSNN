from itertools import product
import random

import numpy as np
import pytest

from branchpairs.prepare import demonstrate
from branchpairs.spec import HELD, choose, tasks
from branchpairs.trees import audit, draw, graph, recover, separating_round, stable_features


def test_manual_solution():
    assert all(entry["exact"] == 150 for entry in demonstrate().values())


def test_choices():
    rows = [dict(grid=i, valid=35-i, loss=.15) for i in range(8)]
    assert choose("gin0", rows) == choose("gcn", rows) == 0
    assert choose("sage", rows) == choose("gat", rows) == 4
    assert len(set(tasks("screen"))) == 468
    assert len(set(tasks("confirm"))) == 126


@pytest.mark.parametrize("split,m,sign", tuple(product(HELD, (1, 2), (0, 1))))
def test_switch(split, m, sign):
    rng = random.Random(17+sign+2*m)
    for _ in range(3):
        a, b = draw(rng, split, m, sign)
        x, y = graph(rng, a), graph(rng, b)
        l, r, e = audit(x, y, split, m)
        assert (l, r) == (a, b) and e < 1e-9
        assert separating_round(x, x) is None
        with pytest.raises(ValueError):
            recover(dict(x=x["x"], edges=x["edges"][1:]), split)
        with pytest.raises(ValueError):
            audit(y, x, split, m)


def test_permutation_invariance():
    rng = random.Random(3)
    for split in HELD:
        for _ in range(4):
            p, n = draw(rng, split, 2, 0)
            a = stable_features(graph(rng, p))
            for t in (p, n):
                b = stable_features(graph(rng, t))
                assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
