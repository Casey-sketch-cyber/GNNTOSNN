from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp
import random

import pytest

from branchpairs.classical import train
from branchpairs.evaluate import confirmed, infer, selected_keys, setup
from branchpairs.fit import path
from branchpairs.spec import ALL, CLASSIC, HELD, identifier
from branchpairs.trees import draw, graph
from synrace.neural import Bank
from synrace.train import fit_one


def samples(i):
    rng = random.Random(737+i)
    cases = [graph(rng, x) for j in range(4) for x in draw(rng, "train", 1, j % 2)]
    return cases, [1, 0]*4


def test_dry_predictions(tmp_path):
    assert len(set(selected_keys())) == 162
    (tmp_path/"predictions").mkdir()
    groups = {}
    registry = dict(records={"D4-0": groups})
    tv = samples(0), samples(1)
    tr, v = [Bank(*item, "cpu") for item in tv]
    plan = []
    for alg in ALL:
        k = (0, alg, "fixed" if alg in CLASSIC else "c0")
        plan.append(k)
        output = path(tmp_path, k)
        output.parent.mkdir(parents=True, exist_ok=True)
        if alg in CLASSIC:
            groups[alg] = train(alg, tv, 76, output)
        else:
            groups[alg] = dict(confirm=[fit_one(alg, 4, 76, tr, tr.fixed(), v.fixed(), output,
                                                (8, 1, 2))])
    graphs = [dict(x=[0, 0, 0, 0], edges=[(0, 1), (0, 2), (1, 3)])]*512
    parts = {k: graphs for k in HELD}
    with ProcessPoolExecutor(max_workers=2, mp_context=mp.get_context("fork"),
                             initializer=setup, initargs=(tmp_path, "a", registry, parts)) as pool:
        trials = {k: pool.submit(infer, k) for k in plan}
        for key, future in trials.items():
            name, digest = future.result()
            assert name == identifier(*key)
            result = confirmed(tmp_path, registry, "a", key, digest)
            assert len(result["swap"]) == 512
        with pytest.raises(ValueError):
            pool.submit(infer, plan[0]).result()
