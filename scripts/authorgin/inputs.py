"""B 的图内特征、局部双向边、反向边与评估批。"""
from typing import NamedTuple

import numpy as np
import torch

from countgin.base import BINS, CUTS, need
from countgin.batch import view_indices
from countgin.features import statistics
from countgin.graphs import degrees
from . import exact

DIM = {"D": 2+BINS, "L": 7+BINS}


def local(edge, degree):
    """四项邻居度量与两步随机游走回返概率。孤点各量置零。"""
    n = len(degree)
    dst = np.r_[edge[0], edge[1]]
    src = np.r_[edge[1], edge[0]]
    values = degree[src].astype(np.float64)
    smallest, largest = np.full(n, np.inf), np.zeros(n)
    np.minimum.at(smallest, dst, values)
    np.maximum.at(largest, dst, values)
    smallest[degree == 0] = 0

    def average(x):
        return np.bincount(dst, weights=x, minlength=n)/np.maximum(1, degree)
    mean = average(values)
    sd = np.maximum(0., average(values**2)-mean**2)**.5
    returns = average(1./values)
    need(np.isfinite(smallest).all() and np.all((0 <= returns) & (returns <= 1.000001)),
         "单图特征")
    return np.column_stack((smallest, largest, mean, sd, returns))


def node_input(edge, degree):
    x = np.zeros((len(degree), DIM["L"]), np.float32)
    x[:, 0] = 1.
    x[:, 1] = np.log1p(degree)
    x[np.arange(len(degree)), 2+np.searchsorted(CUTS, degree, side="right")] = 1.
    z = local(edge, degree)
    x[:, -5:-1] = np.log1p(z[:, :-1])
    x[:, -1] = z[:, -1]
    return x


def classic_input(p):
    base = statistics(p)["local"]
    # 05b 为多库共用而保留的常数/全零类别列不引入额外信息。
    ptr = p["ptr"].astype(np.int64)
    n = np.diff(ptr)
    d = degrees(p["edge"], int(ptr[-1]))
    rw = local(p["edge"], d)[:, -1]
    g = np.repeat(np.arange(len(n), dtype=np.int64), n)
    bins = np.minimum((16*rw).astype(int), 15)
    counts = np.bincount(g*16+bins, minlength=len(n)*16).reshape(-1, 16)
    mu = np.add.reduceat(rw, ptr[:-1])/n
    var = np.maximum(0., np.add.reduceat(rw*rw, ptr[:-1])/n-mu*mu)
    extra = np.column_stack((counts, counts/n[:, None], mu, np.sqrt(var),
                             np.minimum.reduceat(rw, ptr[:-1]), np.maximum.reduceat(rw, ptr[:-1])))
    return {"local": base, "returns": np.column_stack((base, extra))}


class Graph(NamedTuple):
    x: torch.Tensor
    n: torch.Tensor
    owner: torch.Tensor
    deg: torch.Tensor
    row: torch.Tensor
    col: torch.Tensor
    rev: torch.Tensor
    y: torch.Tensor | None


def arcs(edges, degree):
    """每条有向边反向所在的位置，按收点分段，每段按发送点排序。"""
    size = edges.shape[1]
    row, col = np.r_[edges[0], edges[1]], np.r_[edges[1], edges[0]]
    order = np.lexsort((col, row))
    inverse = np.empty_like(order)
    inverse[order] = np.arange(len(order))
    rev = inverse[np.where(order < size, order+size, order-size)]
    row, col = row[order], col[order]
    need(np.array_equal(row[rev], col) and np.array_equal(col[rev], row)
         and np.array_equal(np.bincount(row, minlength=len(degree)), degree)
         and np.array_equal(rev[rev], np.arange(len(rev))), "反向边对齐")
    return row, col, rev


class Bank:
    def __init__(self, p, device):
        self.device = device
        self.ptr = p["ptr"].astype(np.int64)
        self.eptr = 2*p["eptr"].astype(np.int64)
        self.count = len(self.ptr)-1
        degree = degrees(p["edge"], int(self.ptr[-1]))
        edge = arcs(p["edge"], degree)
        self.avg_log = float(np.log1p(degree.astype(np.float64)).mean())
        self.x = torch.as_tensor(node_input(p["edge"], degree), device=device)
        self.deg = torch.as_tensor(degree.astype(np.int64), device=device)
        self.row, self.col, self.rev = tuple(torch.as_tensor(x.astype(np.int64), device=device)
                                             for x in edge)
        self.y = torch.tensor(p["y"], dtype=torch.long, device=device) if "y" in p else None

    def batch(self, order):
        size, owner, ids, _ = view_indices(self.ptr, order, self.device)
        _, edge_owner, which, shift = view_indices(self.eptr, order, self.device)
        delta = self.ptr[order]-(np.cumsum(np.diff(self.ptr)[order])-np.diff(self.ptr)[order])
        offsets = torch.as_tensor(delta, device=self.device).index_select(0, edge_owner)
        row = self.row.index_select(0, which)-offsets
        col = self.col.index_select(0, which)-offsets
        rev = self.rev.index_select(0, which)-shift
        y = None if self.y is None else self.y.index_select(0, torch.as_tensor(order, device=self.device))
        return Graph(self.x.index_select(0, ids), size, owner, self.deg.index_select(0, ids),
                     row, col, rev, y)


class AuthorBank(exact.Raw):
    def __init__(self, p, device):
        self.count = len(p["n"])
        # H 无标签。此哨兵只占用批索引末项，前向不接触。
        y = p["y"].copy() if "y" in p else np.full(self.count, -1, np.int64)
        super().__init__(dict(n=p["n"], m=p["m"], adj=p["adj"].copy(), y=y), device)


def fixed_batches(bank):
    return [bank.batch(np.arange(i, min(bank.count, i+64), dtype=np.int64))
            for i in range(0, bank.count, 64)]
