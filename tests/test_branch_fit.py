"""无色配对模型约束、重载与输入隔离。"""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import random

import numpy as np
import pytest
import torch

from branchpairs.classical import detail, train
from branchpairs.fit import receipt, run, setup
from branchpairs.spec import CLASSIC, seed
from branchpairs.trees import draw, graph, single
from synrace.common import NEURAL, record
from synrace.neural import Bank
from synrace.train import fit_one, restore


def independent(n, s):
    rng = random.Random(s)
    rows = [(graph(rng, nodes), 1-i) for j in range(n)
            for i, nodes in enumerate(draw(rng, "train", 1+j % 2, (j//2) % 2))]
    x, y = zip(*rows, strict=True)
    return list(x), list(y)


@pytest.mark.parametrize("alg", CLASSIC)
def test_fit_classic(alg, tmp_path):
    sets = independent(64, 48), independent(16, 54)
    start = seed(0, "fixed")
    row = train(alg, sets, start, tmp_path/"model.pkl")
    brief = detail(alg, row, start, 0)
    assert len(brief["grid"]) == dict(wl=112, svm=56, tree=8, joint=84)[alg]
    assert row["valid"] == max(s["valid"] for s in row["grid"])
    if alg in ("tree", "svm"):
        assert row["valid"] == 16


@pytest.mark.parametrize("alg", NEURAL)
def test_fit_neural(alg, tmp_path):
    tr = Bank(*independent(8, 100), "cpu")
    va = Bank(*independent(4, 103), "cpu")
    for idx in (0, 7):
        dest = tmp_path/f"case-{idx}.pt"
        row = fit_one(alg, idx, 61, tr, tr.fixed(), va.fixed(), dest, (8, 2, 2))
        model = restore(dest, row, alg, "cpu")
        out = model(va.fixed()[0])
        assert torch.isfinite(out).all()
        if idx == 0 and alg in ("sage", "gat"):
            torch.testing.assert_close(out[::2], out[1::2], rtol=1e-4, atol=1e-5)


def test_worker(tmp_path):
    (tmp_path/"bags").mkdir()
    files = {}
    for part, qty in (("train", 64), ("valid", 16)):
        name = "0-"+part
        x, y = independent(qty, 91+qty)
        a = single(x)
        assert np.array_equal(a[::2], a[1::2])
        files[name] = record(tmp_path/"bags"/(name+".json"), [x, y])
    data = dict(task=dict(files=files))
    key = (0, "joint", "fixed")
    with ProcessPoolExecutor(max_workers=1, mp_context=mp.get_context("fork"),
                             initializer=setup, initargs=(tmp_path, "mock", data)) as pool:
        assert pool.submit(run, (key, None)).result()[0] == "D4-0/joint/fixed"
        with pytest.raises(ValueError):
            pool.submit(run, (key, None)).result()
    assert receipt(tmp_path, "mock", key)["reload_ok"]
