"""按图统计。核分类的列标签仅用于判等，内积和直方图交集用整数累加。"""
import ctypes
import subprocess

import numpy as np
from scipy.sparse import csr_matrix

from .base import BINS, CUTS, HERE, TAGS, need
from .graphs import degrees


def statistics(p):
    """由同一批逐点量构造树模型的三层输入，仅局部统计另用于 RBF。"""
    ptr = p["ptr"]
    n, graphs = int(ptr[-1]), len(ptr)-1
    size = np.column_stack((np.diff(ptr), np.diff(p["eptr"]))).astype(np.float64)
    gid = np.repeat(np.arange(graphs, dtype=np.int64), np.diff(ptr))
    degree = degrees(p["edge"], n).astype(np.float64)
    src = np.concatenate((p["edge"][0], p["edge"][1]))
    dst = np.concatenate((p["edge"][1], p["edge"][0]))
    vals = degree[src]
    low = np.full(n, np.inf)
    high = np.zeros(n)
    np.minimum.at(low, dst, vals)
    np.maximum.at(high, dst, vals)
    low[degree == 0] = 0
    mean = np.bincount(dst, weights=vals, minlength=n)/np.maximum(degree, 1)
    moment = np.bincount(dst, weights=vals*vals, minlength=n)/np.maximum(degree, 1)
    std = np.sqrt(np.maximum(0, moment-mean**2))

    def histogram(a, width):
        counts = np.bincount(gid*width+a, minlength=graphs*width).reshape(graphs, width)
        need(np.array_equal(counts.sum(1), size[:, 0]), "统计直方图")
        return np.column_stack((counts, counts/size[:, :1]))

    def summary(a):
        total = np.add.reduceat(a, ptr[:-1])
        mu = total/size[:, 0]
        sd = np.sqrt(np.maximum(0, np.add.reduceat(a*a, ptr[:-1])/size[:, 0]-mu**2))
        return np.column_stack((histogram(np.searchsorted(CUTS, a, side="right"), BINS),
                                np.minimum.reduceat(a, ptr[:-1]), np.maximum.reduceat(a, ptr[:-1]),
                                mu, sd))

    base = np.column_stack((size, histogram(p["colors"][0], TAGS), summary(degree)))
    local = np.column_stack((base, summary(low), summary(high), summary(mean), summary(std)))
    need(np.isfinite(local).all(), "统计量非有限")
    return {"size": size, "degree": base, "local": local, "ldp": local}


def kernel_library(dest):
    out = dest/"kernel05b.so"
    need(not out.exists(), "已有核库")
    subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra",
                    "-Werror", str(HERE/"kernel.cpp"), "-o", str(out)], check=True)
    return out


def postings(matrix):
    col = matrix.tocsc()
    need(col.has_canonical_format, "重复核条目")
    return tuple(np.ascontiguousarray(v, np.int32) for v in (col.indptr, col.indices, col.data))


def counts(x, width):
    colors, ptr = x
    need(len(ptr) > 1 and ptr[0] == 0 and ptr[-1] == len(colors)
         and np.all(np.diff(ptr) > 0) and colors.min() >= 0 and colors.max() < width,
         "图核计数边界")
    # sum_duplicates 会原地排序、压缩 indices 并改写 indptr，绝不能借用图包内存。
    a = csr_matrix((np.ones(len(colors), dtype=np.int32), colors.copy(), ptr.copy()),
                   shape=(len(ptr)-1, width))
    a.sum_duplicates()
    return a


def kernels(lib, train, other, include_train=True):
    """同时计算 K(T,T)、K(待测,T)；推理时不重算训练核。每张图的自范数仅用其自身。"""
    step = ctypes.CDLL(str(lib)).accumulate05b
    arr = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS")
    buf = np.ctypeslib.ndpointer(np.int64, ndim=2, flags="C_CONTIGUOUS")
    step.argtypes = [ctypes.c_int, ctypes.c_int]+[arr]*6+[buf, buf]
    step.restype = None
    nt, no = len(train["ptr"])-1, len(other["ptr"])-1
    parts = [train, other] if include_train else [other]
    outputs = [(np.zeros((b, nt), np.int64), np.zeros((b, nt), np.int64))
               for b in ([nt, no] if include_train else [no])]
    diag_t = np.zeros(nt, np.int64)
    diag_o = np.zeros(no, np.int64)
    for r in range(5):
        t, o = train["colors"][r], other["colors"][r]
        width = int(max(t.max(), o.max()))+1
        # 三库颜色均为有界的整数等价类标识。原始编号不作连续特征。
        need(0 <= min(t.min(), o.min()) and width < 10_000_000, "颜色范围")
        a, b = counts((t, train["ptr"]), width), counts((o, other["ptr"]), width)
        for mat, diagonal in ((a, diag_t), (b, diag_o)):
            diagonal += np.add.reduceat(mat.data.astype(np.int64)**2, mat.indptr[:-1])
        active = np.unique(a.indices)
        left = postings(a[:, active])
        right = postings(b[:, active])
        for part, output in zip(parts, outputs, strict=True):
            step(len(active), nt, *left, *(left if part is train else right), *output)
    result = {}
    for i, (name, vt, vo) in enumerate((("wl", diag_t, diag_o),
                                        ("oa", 5*np.diff(train["ptr"].astype(np.int64)),
                                         5*np.diff(other["ptr"].astype(np.int64))))):
        def normalize(x, diag, base):
            return x.astype(np.float64)/np.sqrt(np.outer(diag.astype(np.float64), base))
        km = normalize(outputs[-1][i], vo, vt)
        need(np.isfinite(km).all() and km.min() >= 0 and km.max() <= 1+1e-10, "非正规核")
        kk = normalize(outputs[0][i], vt, vt) if include_train else None
        if include_train:
            need(np.array_equal(np.diag(kk), np.ones(nt)) and np.array_equal(kk, kk.T),
                 "对称或归一错误")
        result[name] = (kk, km)
    return result
