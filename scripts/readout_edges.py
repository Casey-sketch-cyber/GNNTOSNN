"""按图提取邻居同拍残差。快速版和慢版分别实现，逐图核对。"""
import ctypes as ct
from pathlib import Path
import subprocess

import numpy as np

from gin_noise import require

SOURCE = Path("scripts/readout_edges.cpp")
PARTS = ("R", "V", "W")
FLAGS = ["-std=c++17", "-Wall", "-Wextra", "-Werror", "-O3", "-march=native",
         "-ffp-contract=off", "-fPIC", "-shared"]


def compile_library(path):
    require(not path.exists() and not path.is_symlink(), "本次归约库已存在")
    subprocess.run(["g++", *FLAGS, str(SOURCE), "-o", str(path)], check=True)
    path.chmod(0o500)


def library(path):
    routine = ct.CDLL(str(path.resolve(strict=True))).reduce_graph
    routine.restype = ct.c_int
    routine.argtypes = [ct.c_int]*3+[ct.c_void_p]*7
    return routine


def priorities(seed, part, index, shape):
    require(type(seed) is int and part in PARTS and type(index) is int and index >= 0, "置乱流错误")
    return np.random.PCG64([47031, seed, PARTS.index(part), index]).random_raw(shape)


def reduce_graph(routine, edges, codes, current, ranks):
    require(codes.ndim == 3 and codes.shape[0] == 4 and current.shape == ranks.shape == codes.shape
            and edges.ndim == 2 and edges.shape[0] == 2 and codes.dtype == np.uint8
            and ranks.dtype == np.uint64 and current.dtype == np.float64
            and edges.dtype == np.int64, "图归约输入形状或精度变化")
    _, n, d = codes.shape
    m = edges.shape[1]
    require(0 < n <= 8192 and 0 < d <= 146 and 0 < m < 2**31, "图大小超界")
    out, stats = np.empty((4, 11, d), np.float64), np.empty((4, 5), np.int64)
    inputs = [np.ascontiguousarray(a) for a in (*edges, codes, current, ranks)]
    status = routine(n, m, d, *(a.ctypes.data for a in [*inputs, out, stats]))
    require(status == 0, f"归约异常代码 {status}")
    require(np.isfinite(out).all() and np.all(stats[:, 0] == m*d)
            and np.all(stats[:, 1] <= m*d) and np.all(stats[:, 2:] <= stats[:, 1:2])
            and stats.min() >= 0, "统计量非法")
    return out, stats


def reference(edges, codes, current, ranks):
    """独立 NumPy 直算。直接在边上还原八个时刻，不使用位运算内核。"""
    _, n, d = codes.shape
    src, dst = edges
    degree = np.bincount(dst, minlength=n)
    seq = np.unpackbits(codes[..., None], axis=-1, bitorder="little").astype(np.float64)
    out, stats = np.zeros((4, 11, d)), np.zeros((4, 5), dtype=np.int64)
    for l in range(4):
        for c in range(d):
            x, a = seq[l, :, c], current[l, :, c]
            r, v = x.mean(axis=1), 8*a-4*x.sum(axis=1)
            actual = (x[src]*x[dst]).sum(axis=1)
            stats[l, 0] += len(src)
            active = (src != dst) & (r[src] > 0) & (r[src] < 1) & (r[dst] > 0) & (r[dst] < 1)
            stats[l, 1] += active.sum()
            out[l, :5, c] = [z.mean() for z in (
                r[src]*r[dst], np.minimum(r[src], r[dst]), a[src]*a[dst],
                np.abs(a[src]-a[dst]), v[src]*v[dst])]
            out[l, 6, c] = r[dst].mean()
            for k, extra in enumerate((np.zeros(n), np.digitize(degree, [8, 9]),
                                      np.digitize(v/4, [0., .5, 1.]))):
                _, inv = np.unique(np.stack((r, extra), axis=1), axis=0, return_inverse=True)
                labels = inv.reshape(-1)
                sizes = np.bincount(labels)
                perm = np.empty_like(x)
                sums = np.zeros((len(sizes), 8))
                for j in range(len(sizes)):
                    ids = np.flatnonzero(labels == j)
                    keys = ranks[l, ids, c]
                    require(len(np.unique(keys)) == len(keys), "优先级冲突")
                    perm[ids] = x[ids[np.argsort(keys)]]
                    sums[j] = x[ids].sum(axis=0)
                mu = (sums/sizes[:, None])[labels]
                expected = (mu[src]*mu[dst]).sum(axis=1)
                same = (labels[src] == labels[dst]) & (src != dst)
                shared = labels[src[same]]
                m, y = sizes[shared], sums[shared]
                expected[same] = ((y*y-y).sum(axis=1)/(m*(m-1)))
                expected[src == dst] = actual[src == dst]
                random = (perm[src]*perm[dst]).sum(axis=1)
                stats[l, k+2] += np.count_nonzero(actual != random)
                out[l, k+7, c] = (actual-expected).mean()/8.
                if not k:
                    out[l, 5, c] = expected.mean()/8.
                    out[l, 10, c] = (random-expected).mean()/8.
    return out, stats


def crosscheck(result, edges, codes, current, ranks):
    expected, stats = reference(edges, codes, current, ranks)
    # 两个可能有正负相消的连续乘积按边上绝对项的均值缩放。
    src, dst = edges
    scale = np.maximum(1., np.abs(expected))
    final = 8*current-4*np.unpackbits(codes[..., None], axis=-1).sum(axis=-1).astype(float)
    for k, y in ((2, current), (4, final)):
        for l in range(4):
            scale[l, k] = np.maximum(scale[l, k], np.abs(y[l, src]*y[l, dst]).mean(axis=0))
    gap = float((np.abs(result[0]-expected)/scale).max())
    require(gap <= 1.e-11, "同拍逐边直算误差过大")
    np.testing.assert_array_equal(result[1], stats)
    return gap
