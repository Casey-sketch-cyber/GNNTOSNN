from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import product
import multiprocessing as mp
import os
import random

import numpy as np
import pytest
import torch

from synrace.common import GRID, NEURAL, record
from synrace.neural import Bank, Net, conf
from synrace.train import fit_one, restore

from jointcount.classical import fit
from jointcount.features import joint_one, simple
from jointcount.fit import candidates, checked, choose, confirmations, configure, do_fit, lookup
from jointcount.generate import centers, graph
from jointcount.spec import CLASSIC, STRATA, TASKS


def dev(task, split, n):
    rng = random.Random(75122+int(split == "train"))
    rows = [(graph(rng, task, z), 1-i)
            for _ in range(n//4) for st in STRATA
            for i, z in enumerate(centers(rng, task, split, st))]
    rng.shuffle(rows)
    x, y = zip(*rows, strict=True)
    return list(x), list(y)


def test_counts():
    screen = list(candidates())
    confirm = list(confirmations())
    assert len(set(screen+confirm)) == len(screen+confirm) == 2376
    assert len(confirm) == 504
    for key in screen+confirm:
        number = lookup(*key)[0]
        assert 560200 <= number <= 563285
    assert choose([dict(grid=i, valid=10, loss=1 if i < 4 else .5) for i in range(8)]) == 4


@pytest.mark.parametrize("alg", CLASSIC)
def test_classic(alg, tmp_path):
    x, y = dev("C2", "train", 24), dev("C2", "valid", 8)
    info = fit(alg, (x, y), 75122, tmp_path/"model.pkl")
    assert len(info["grid"]) == {"tree": 8, "svm": 56, "wl": 112, "joint": 42}[alg]
    assert info["valid"] == max(s["valid"] for s in info["grid"])
    if alg in ("tree", "svm"):
        assert info["valid"] == 8


@pytest.mark.parametrize("alg", NEURAL)
def test_neural(alg, tmp_path):
    conf("cpu")
    train = Bank(*dev("C1", "train", 8), "cpu")
    val = Bank(*dev("C1", "valid", 4), "cpu")
    for index in (0, 7):
        path = tmp_path/f"{index}.pt"
        info = fit_one(alg, index, 47, train, train.fixed(), val.fixed(), path, (8, 2, 2))
        m = restore(path, info, alg, "cpu")
        assert torch.isfinite(m(val.fixed()[0])).all()
        assert info["updates"] <= 4


def test_numbering():
    rng = random.Random(145)
    for task in TASKS:
        p, n = centers(rng, task, "train", STRATA[1])
        g, g2, g3 = [graph(rng, task, row) for row in (p, p, n)]
        f = simple([g, g2, g3])
        assert np.array_equal(f[0], f[1]) and np.array_equal(f[1], f[2])
        assert np.array_equal(joint_one(g), joint_one(g2))
        assert not np.array_equal(joint_one(g), joint_one(g3))
        batch = Bank([g, g2], None, "cpu").fixed()[0]
        for alg in NEURAL:
            out = Net(alg, 4, 1.).eval()(batch)
            torch.testing.assert_close(out[0], out[1], rtol=.0001, atol=.0001)


def test_worker(tmp_path):
    (tmp_path/"bags").mkdir()
    files = {}
    for part, qty in (("train", 64), ("valid", 16)):
        name = "F1-0-"+part
        files[name] = record(tmp_path/"bags"/(name+".json"), dev("F1", part, qty))
    mock = dict(tasks={"F1": {"files": files}})
    # 此处只跑很小的经典项，确认进程独占和输入限制。
    key = ("F1-0", "joint", "fixed")
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("fork"),
                             initializer=configure, initargs=(tmp_path, "test", mock)) as pool:
        assert pool.submit(do_fit, (key, None)).result()[0] == key
        with pytest.raises(ValueError):
            pool.submit(do_fit, (key, None)).result()
    assert checked(tmp_path, "test", key)["reload_ok"]
