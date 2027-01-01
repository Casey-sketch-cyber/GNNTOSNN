import copy
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import random

import numpy as np
import pytest

from jointcount.blind import correct, infer_one, isolated, keys, setup, validate_predictions
from jointcount.classical import fit
from jointcount.fit import paths
from jointcount.freeze import classic_summary, trace
from jointcount.generate import centers, graph
from jointcount.metrics import compute, decode
from jointcount.recount import verify_scores
from jointcount.spec import ALL, CLASSIC, HELD, STRATA, TASKS, seed
from synrace.common import NEURAL, fetch, record
from synrace.neural import Bank
from synrace.train import fit_one


def fixture(split):
    rng = random.Random(888+int(split == "train"))
    cases = [graph(rng, "C1", z) for s in STRATA for z in centers(rng, "C1", split, s)]
    return cases, [1, 0]*4


def test_closed(tmp_path):
    path = tmp_path/"key.json"
    sha = record(path, [2, 3, 1, 0], 0)
    with pytest.raises(ValueError):
        fetch(path)
    with pytest.raises(ValueError):
        with isolated(path, "wrong"):
            pass
    assert path.stat().st_mode & 0o777 == 0
    with isolated(path, sha) as value:
        assert value == [2, 3, 1, 0] and path.stat().st_mode & 0o777 == 0


def test_fake_predictions(tmp_path):
    (tmp_path/"predictions").mkdir()
    tv = fixture("train"), fixture("valid")
    frozen = {"records": {"C1-0": {}}}
    train, val = [Bank(*x, "cpu") for x in tv]
    plan = []
    for alg in ALL:
        key = ("C1-0", alg, "fixed" if alg in CLASSIC else "c0")
        plan.append(key)
        dest, _ = paths(tmp_path, key)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if alg in CLASSIC:
            r = fit(alg, tv, 5982, dest)
        else:
            r = dict(confirm=[fit_one(alg, 1, 5982, train, train.fixed(), val.fixed(), dest,
                                      (8, 1, 2))])
        frozen["records"]["C1-0"][alg] = r
    # 三份无标签预演，单图编号与计分方向另测。只有测试图在此重复。
    # 保持非零度，使用紧凑输入。
    graphs = [dict(x=[1, 0, 1, 2, 3], edges=[(0, 1), (0, 2), (0, 3), (0, 4)])]*512
    parts = {k: graphs for k in HELD}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("fork"),
                             initializer=setup, initargs=(tmp_path, frozen, "a", parts)) as pool:
        work = {k: pool.submit(infer_one, k) for k in plan}
        for key, future in work.items():
            name, sha = future.result()
            assert name == "/".join(key)
            outputs = validate_predictions(tmp_path, frozen, "a", key, sha)
            assert len(outputs["capacity"]) == 512
        with pytest.raises(ValueError):
            pool.submit(infer_one, plan[0]).result()


def test_inverse_and_gates():
    rng = np.random.default_rng(58)
    p = rng.permutation(512)
    y = np.tile([1, 0], 256)
    assert decode(correct(y[p], np.argsort(p))).sum() == 512
    x, flags = {}, {}
    for task in TASKS:
        for size in ("small", "full"):
            flags[task+"/"+size] = {a: dict(limited=False) for a in ALL}
        for key in keys(task):
            name = "/".join(key)
            scores = {}
            for split in HELD:
                if key[1] == "gin0":
                    pred = y
                elif key[1] in ("svm", "tree"):
                    pred = np.zeros(512, int)
                else:
                    pred = rng.integers(2, size=512)
                scores[split] = correct(pred, np.arange(512))
            x[name] = scores
    flags["C1/full"]["pna"]["limited"] = True
    results = compute(x, flags)
    assert len(results["passed"]) == 21
    assert verify_scores(x, results, flags)["comparisons"] == 384
    results["cells"]["C1/full/same"]["results"]["gin0"]["pair"] = 0
    with pytest.raises(ValueError):
        verify_scores(x, results, flags)
