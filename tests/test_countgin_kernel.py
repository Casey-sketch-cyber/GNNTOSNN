"""05b 回归：独立参照只读拷贝，避免核和参照一起改错。"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from countgin.base import fingerprint
from countgin.batch import Bank
from countgin.classic import matrices, predict, svm_fit
from countgin.features import counts, kernel_library, kernels, statistics
from countgin.synthetic import synthetic
from test_countgin_fit import exact


def freeze(x):
    return fingerprint(*(x[k] for k in sorted(x)))


def fake(key, seed):
    a = synthetic(key, 19, 6, seed)
    a["colors"][3].fill(2)
    return a


def test_alias():
    a = fake("n1", 700)
    prev = freeze(a)
    t = counts((a["colors"][3], a["ptr"]), 8)
    assert prev == freeze(a), "合并重复颜色改写了输入"
    assert not np.shares_memory(t.indptr, a["ptr"])
    assert not np.shares_memory(t.indices, a["colors"][3])


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    return kernel_library(tmp_path_factory.mktemp("math"))


def copy_graph(p):
    return {k: x.copy() for k, x in p.items()}


def permute_graphs(a, order):
    ids = [np.arange(a["ptr"][i], a["ptr"][i+1]) for i in order]
    return {"colors": a["colors"][:, np.concatenate(ids)],
            "ptr": np.r_[0, np.cumsum([len(x) for x in ids])].astype(np.int32)}


@pytest.mark.parametrize("key", ("rb", "r5", "n1"))
@pytest.mark.parametrize("dtype,readonly", ((np.int32, False), (np.int64, False), (np.int32, True)))
def test_consumers(library, key, dtype, readonly):
    a, b = fake(key, 727), fake(key, 835)
    b["colors"][4, :4] = 91
    for item in (a, b):
        for field in ("ptr", "colors"):
            item[field] = item[field].astype(dtype)
        if readonly:
            for value in item.values():
                value.setflags(write=False)
    original, validation = copy_graph(a), copy_graph(b)
    before = statistics(a)["local"]
    original_z = Bank(a, key, "cpu").z.numpy().copy()
    alt = kernels(library, a, b, False)
    results = kernels(library, a, b, True)
    assert (freeze(a), freeze(b)) == (freeze(original), freeze(validation))
    for name, t, v in matrices(library, a, b, True):
        if name in results:
            assert np.array_equal(t, results[name][0])
            assert np.array_equal(v, results[name][1])
    assert np.array_equal(original_z, Bank(a, key, "cpu").z.numpy())
    assert np.array_equal(before, statistics(a)["local"])
    assert (freeze(a), freeze(b)) == (freeze(original), freeze(validation))
    rng = np.random.default_rng(119)
    t_order = rng.permutation(len(a["y"]))
    v_order = rng.permutation(len(b["y"]))
    shuffled = kernels(library, permute_graphs(original, t_order), permute_graphs(validation, v_order))
    ta, vb = copy_graph(original), copy_graph(validation)
    for h in range(6):
        permutation = 2000-13*rng.permutation(100)
        ta["colors"][h] = permutation[original["colors"][h]]
        vb["colors"][h] = permutation[validation["colors"][h]]
    ta["colors"][5].fill(0)
    vb["colors"][5].fill(17)
    renamed = kernels(library, ta, vb)
    for name, (train, other) in results.items():
        assert np.array_equal(train, exact(original, original, name))
        assert np.array_equal(other, exact(validation, original, name))
        assert np.array_equal(alt[name][1], other)
        assert np.array_equal(shuffled[name][0], train[t_order][:, t_order])
        assert np.array_equal(shuffled[name][1], other[v_order][:, t_order])
        assert np.array_equal(renamed[name][0], train)
        assert np.array_equal(renamed[name][1], other)
        state = svm_fit(name, train, a["y"], 1)
        separate = svm_fit(name, exact(original, original, name), a["y"], 1)
        assert np.array_equal(state["model"].support_, separate["model"].support_)
        assert np.array_equal(predict(state, other), predict(separate, exact(validation, original, name)))
        assert np.array_equal(predict(state, other), predict(state, renamed[name][1]))
        assert np.array_equal(predict(state, other)[v_order],
                              predict(state, shuffled[name][1][:, np.argsort(t_order)]))


def test_single_node(library):
    z = {"ptr": np.arange(4, dtype=np.int32), "colors": np.zeros((6, 3), np.int32)}
    t = {"ptr": np.arange(4, dtype=np.int32), "colors": np.ones((6, 3), np.int32)}
    for train, cross in kernels(library, z, t).values():
        assert np.all(train == 1.) and np.all(cross == 0.)
