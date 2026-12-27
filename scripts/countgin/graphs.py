"""TU 简单图、精确 WL 颜色分组及保度换边，目标标签不进入几何计算。"""
from __future__ import annotations

import ctypes
import subprocess
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

from .base import DATA, HERE, TAGS, fingerprint, need


def library(tmp):
    out = Path(tmp)/"count05b.so"
    need(not out.exists(), "编译输出已存在")
    subprocess.run(["g++", "-std=c++17", "-O3", "-fPIC", "-shared", "-Wall", "-Wextra",
                    "-Werror", str(HERE/"graphs.cpp"), "-o", str(out)], check=True)
    dll = ctypes.CDLL(str(out))
    arr = np.ctypeslib.ndpointer(np.int32, ndim=1, flags=("C_CONTIGUOUS", "ALIGNED"))
    dll.refine.argtypes = [ctypes.c_int, ctypes.c_int, arr, arr, arr, ctypes.c_int]
    dll.rewire.argtypes = [ctypes.c_int, ctypes.c_int, arr, arr, arr, arr]
    return dll


def table(z, name, field, width=1):
    path = f"{name}/{name}_{field}.txt"
    need(z.namelist().count(path) == 1 and z.getinfo(path).file_size < 500_000_000,
         "归档字段数或大小异常 "+field)
    with z.open(path) as fp:
        x = np.loadtxt(fp, dtype=np.int64, delimiter=",", ndmin=2, comments=None)
    need(len(x) > 0 and x.shape[1] == width and x.min() >= -(2**30) and x.max() < 2**30,
         "整数列格式异常 "+field)
    return x[:, 0] if width == 1 else x


def offsets(ids, count):
    return np.r_[0, np.cumsum(np.bincount(ids, minlength=count))].astype(np.int32)


def simple(gid, pairs):
    n = len(gid)
    need(0 < n < 100_000_000 and len(pairs) < 100_000_000, "超出表示范围")
    u, v = pairs.astype(np.int64).T
    need(np.all((pairs >= 0) & (pairs < n)), "端点越界")
    need(np.all(gid[u] == gid[v]), "跨图边")
    forward, f = np.unique(u[u < v]*n+v[u < v], return_counts=True)
    reverse, r = np.unique(v[u > v]*n+u[u > v], return_counts=True)
    need(np.array_equal(forward, reverse) and np.array_equal(f, r), "正反向不配对")
    return np.stack(divmod(forward, n)).astype(np.int32), {
        "directed_rows": int(len(pairs)), "loop_rows": int(np.sum(u == v)),
        "duplicate_undirected": int(f.sum()-len(forward)),
    }


def parse(path, key):
    name, count, classes, _, _ = DATA[key]
    with ZipFile(path) as z:
        y = table(z, name, "graph_labels")
        gid = table(z, name, "graph_indicator")-1
        need(gid[0] == 0 and gid[-1] == count-1 and np.all(np.diff(gid) >= 0)
             and np.all(np.bincount(gid) > 0), "图指示缺失或无序")
        tags = table(z, name, "node_labels") if key == "n1" else np.zeros_like(gid)
        need(tags.shape == gid.shape and tags.min() >= 0 and tags.max() < TAGS, "节点类别异常")
        edges, info = simple(gid, table(z, name, "A", 2)-1)
    _, y = np.unique(y, return_inverse=True)
    need(len(y) == count and len(np.unique(y)) == classes, "图数或类别不匹配")
    return offsets(gid, count), tags.astype(np.int32), edges, y.astype(np.int32), info


def degrees(e, n):
    return np.bincount(e.ravel(), minlength=n).astype(np.int32)


def components(e, n):
    matrix = csr_matrix((np.ones(e.shape[1], dtype=np.int8), tuple(e)), shape=(n, n))
    return connected_components(matrix, directed=False, return_labels=False)


def signatures(colors, ptr):
    # 每一轮按图内颜色多重集排序，完整的字节串作 dict 键，哈希相撞仍逐字节判等。
    # 每一串有相同的固定轮数及定宽 int32，因此长度决定各轮边界。
    ids = {}
    result = []
    for lo, hi in zip(ptr[:-1], ptr[1:], strict=True):
        rep = np.sort(colors[:, lo:hi], axis=1).astype("<i4", copy=False).tobytes()
        result.append(ids.setdefault(rep, len(ids)))
    return np.array(result, dtype=np.int32)


def geometry(dll, key, ptr, tags, edges):
    n, m, graphs = len(tags), edges.shape[1], len(ptr)-1
    need(0 < n < 100_000_000 and 0 <= m < 100_000_000 and edges.shape == (2, m)
         and ptr[0] == 0 and ptr[-1] == n and np.all(np.diff(ptr) > 0), "输入范围")
    gid = np.repeat(np.arange(graphs, dtype=np.int32), np.diff(ptr))
    edges = np.ascontiguousarray(edges, dtype=np.int32)
    u, v = edges
    need(np.all((u >= 0) & (u < v) & (v < n)) and np.all(gid[u] == gid[v])
         and np.all(np.diff(u.astype(np.int64)*n+v) > 0), "须为排序无环简单图")
    eptr = offsets(gid[u], graphs)
    colors = np.empty((6, n), dtype=np.int32)
    colors[0] = tags
    need(dll.refine(n, m, u, v, colors.ravel(), 5) == 0, "WL 计算失败")
    group = signatures(colors, ptr)
    before = fingerprint(ptr, tags, degrees(edges, n))
    swaps = edges.copy()
    accepted = np.zeros(graphs, dtype=np.int32)
    need(dll.rewire(graphs, list(DATA).index(key), eptr, *swaps, accepted) == 0, "换边失败")
    code = np.sort(swaps[0].astype(np.int64)*n+swaps[1])
    a, b = divmod(code, n)
    need(np.all(np.diff(code) > 0) and np.all(a < b) and np.all(gid[a] == gid[b])
         and np.all(gid[a] == gid[u]), "换边图不简单或跨图")
    swaps = np.stack([a, b]).astype(np.int32)
    deg = degrees(edges, n)
    need(before == fingerprint(ptr, tags, degrees(swaps, n)) and np.array_equal(tags, colors[0]),
         "换边改变逐点输入")
    removed = ~np.isin(u.astype(np.int64)*n+v, code, assume_unique=True, kind="sort")
    changed = np.bincount(gid[u[removed]], minlength=graphs)
    orig_cc, alt_cc = [], []
    for i in range(graphs):
        cut = slice(eptr[i], eptr[i+1])
        size = int(ptr[i+1]-ptr[i])
        orig_cc.append(components(edges[:, cut]-ptr[i], size))
        alt_cc.append(components(swaps[:, cut]-ptr[i], size))
    attempts = int(10*np.diff(eptr)[np.diff(eptr) >= 2].sum())
    sizes = np.diff(ptr)
    summary = {
        "graphs": graphs, "nodes": n, "edges": m, "min_nodes": int(sizes.min()),
        "max_nodes": int(sizes.max()), "isolates": int(np.sum(deg == 0)),
        "graphs_with_isolates": int(np.unique(gid[deg == 0]).size), "max_degree": int(deg.max()),
        "categories": int(len(np.unique(tags))), "components": int(sum(orig_cc)),
        "disconnected": sum(x != 1 for x in orig_cc), "max_edges": int(np.diff(eptr).max()),
        "original_input_hash": before, "switch": {
            "attempted": attempts, "accepted": int(accepted.sum()), "removed": int(removed.sum()),
            "unchanged": int(np.sum(changed == 0)), "components": int(sum(alt_cc)),
            "disconnected": sum(x != 1 for x in alt_cc),
            "components_changed": int((np.array(orig_cc) != alt_cc).sum()),
            "input_identical": True,
            "sufficient": bool(m > 0 and 5*removed.sum() >= m and 2*np.sum(changed == 0) < graphs),
        },
    }
    return {"ptr": ptr, "edge": edges, "swap": swaps, "eptr": eptr, "colors": colors}, group, summary


def subset(x, choose):
    """仅在准备阶段运行，按原图顺序切成互不共享节点的独立包。"""
    select = np.asarray(choose, dtype=bool)
    keep = np.repeat(select, np.diff(x["ptr"]))
    remap = np.cumsum(keep, dtype=np.int32)-1
    ek = np.repeat(select, np.diff(x["eptr"]))
    out = {"colors": np.ascontiguousarray(x["colors"][:, keep])}
    for name in ("edge", "swap"):
        a = x[name][:, ek]
        need(keep[a].all(), "切分丢端点")
        out[name] = np.ascontiguousarray(remap[a])
    for name in ("ptr", "eptr"):
        out[name] = np.r_[0, np.cumsum(np.diff(x[name])[select])].astype(np.int32)
    return out
