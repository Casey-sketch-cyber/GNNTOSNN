"""逐边与枚举验证快速同拍归约。"""
from itertools import permutations
import shutil
import sys

import numpy as np
import pytest
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))

from readout_edges import compile_library, crosscheck, library, priorities, reduce_graph


@pytest.fixture(scope="module")
def routine(tmp_path_factory):
    if sys.platform != "linux" or not shutil.which("g++"):
        pytest.skip("服务器 g++ 测试")
    path = tmp_path_factory.mktemp("reduce")/"lib.so"
    compile_library(path)
    with pytest.raises(ValueError):
        compile_library(path)
    return library(path)


@pytest.mark.parametrize("n,d", [(1, 1), (9, 17), (101, 146)])
def test_naive(routine, n, d):
    rng = np.random.default_rng(32)
    edges = rng.integers(0, n, (2, 8*n))
    edges[:, 0] = 0
    edges[:, 1] = edges[:, 2]
    x = rng.integers(0, 256, (4, n, d), dtype=np.uint8)
    x[:, 0] = 255
    if n > 1:
        x[:, 1] = 0
    a = rng.normal(1., .9, size=x.shape)
    a[:, 0] = 4.
    p = priorities(1113, "R", 4, x.shape)
    assert np.array_equal(p, priorities(1113, "R", 4, x.shape))
    for s, part, graph in [(1113, "W", 4), (1113, "R", 5), (1114, "R", 4)]:
        assert not np.array_equal(p, priorities(s, part, graph, x.shape))
    z = reduce_graph(routine, edges, x, a, p)
    assert crosscheck(z, edges, x, a, p) < 1.e-10


def test_two_groups_exact_enumeration(routine):
    # 相同计数组内的两端不可同时抽到自己。含异组、同组、自环和重边。
    seq = np.array([3, 6, 12, 240, 15], dtype=np.uint8)
    edges = np.array([[0, 1, 0, 0, 1, 4, 3, 2, 4], [1, 0, 4, 4, 1, 2, 4, 2, 4]], np.int64)
    x = np.tile(seq[None, :, None], (4, 1, 2))
    a = np.ones(x.shape)
    def observed(codes):
        return sum((int(codes[i]) & int(codes[j])).bit_count()
                   for i, j in edges.T)/(8*edges.shape[1])
    values = [observed(l+r) for l in permutations(seq[:3]) for r in permutations(seq[3:])]
    expected = np.mean(values)
    p = priorities(1111, "V", 5, x.shape)
    out, stats = reduce_graph(routine, edges, x, a, p)
    np.testing.assert_allclose(out[:, 5], expected)
    np.testing.assert_allclose(out[:, 7], observed(seq)-expected)
    np.testing.assert_array_equal(stats[:, 1], 12)
    for l in range(4):
        for c in range(2):
            swapped = list(seq[:3][p[l, :3, c].argsort()])+list(seq[3:][p[l, 3:, c].argsort()])
            assert out[l, 10, c] == pytest.approx(observed(swapped)-expected)


def test_invalid_and_independent(routine):
    edges = np.array([[0], [1]], np.int64)
    x = np.tile(np.array([3, 17], np.uint8)[None, :, None], (4, 1, 1))
    a = np.zeros_like(x, dtype=np.float64)
    p = np.zeros_like(x, dtype=np.uint64)
    with pytest.raises(ValueError, match="代码 4"):
        reduce_graph(routine, edges, x, a, p)
    p[:, 1] = 1
    with pytest.raises(ValueError, match="代码 2"):
        reduce_graph(routine, edges+1, x, a, p)
    with pytest.raises(ValueError):
        reduce_graph(routine, edges, x, a.astype(np.float32), p)
    a[0, 0, 0] = np.nan
    with pytest.raises(ValueError, match="代码 3"):
        reduce_graph(routine, edges, x, a, p)
