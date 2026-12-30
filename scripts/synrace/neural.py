"""六个普通网络。相同的节点更新和多层读出，用各模型定义的聚合。"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from authorgin import operators as op
from .common import GRID, NEURAL, check


class Batch(NamedTuple):
    x: torch.Tensor
    n: torch.Tensor
    owner: torch.Tensor
    deg: torch.Tensor
    row: torch.Tensor
    col: torch.Tensor
    rev: torch.Tensor
    y: torch.Tensor | None


class Bank:
    """各图相邻存放，抽出一个批次时整体偏移点号和边号，保留反向边。"""
    def __init__(self, graphs, labels, device):
        self.device = torch.device(device)
        self.size = len(graphs)
        self.n = np.fromiter((len(g["x"]) for g in graphs), np.int64)
        self.m = np.fromiter((2*len(g["edges"]) for g in graphs), np.int64)
        self.start, self.edge_start = self.n.cumsum()-self.n, self.m.cumsum()-self.m
        colors = np.concatenate([np.array(g["x"], dtype=np.int64) for g in graphs])
        n = len(colors)
        edges = np.concatenate([np.asarray(g["edges"], np.int64)+s
                                for g, s in zip(graphs, self.start, strict=True)])
        a, b = edges.T
        row, col = np.r_[a, b], np.r_[b, a]
        order = np.lexsort((col, row))
        inv = np.empty_like(order)
        inv[order] = np.arange(len(order))
        rev = inv[(order + len(edges)) % len(order)]
        row, col = row[order], col[order]
        deg = np.bincount(row, minlength=n)
        check(np.all(deg >= 1) and np.all(np.add.reduceat(deg, self.start) == self.m)
              and np.array_equal(row[rev], col) and np.array_equal(col[rev], row)
              and np.all(colors >= 0) and np.all(colors < 4), "batch packing")
        self.avg = float(np.log1p(deg).mean()) if labels is not None else None
        x = np.column_stack((np.eye(4)[colors], np.log1p(deg),
                             np.eye(16)[np.minimum(deg, 16)-1])).astype(np.float32)
        self.x = torch.from_numpy(x).to(self.device)
        self.deg, self.row, self.col, self.rev = [
            torch.from_numpy(v.astype(np.int64, copy=False)).to(self.device)
            for v in (deg, row, col, rev)]
        self.y = None if labels is None else torch.tensor(labels, dtype=torch.long, device=device)

    def batch(self, ix):
        n, m = self.n[ix], self.m[ix]
        ds = self.start[ix] - (n.cumsum()-n)
        es = self.edge_start[ix] - (m.cumsum()-m)
        block = np.stack((n, m, ds, es, ix))
        sizes, counts, offsets, shifts, order = torch.from_numpy(block).to(self.device).unbind()
        nnodes, nedges = int(n.sum()), int(m.sum())
        owner = torch.repeat_interleave(sizes, output_size=nnodes)
        edge_owner = torch.repeat_interleave(counts, output_size=nedges)
        nodes = torch.arange(nnodes, device=self.device) + offsets.index_select(0, owner)
        delta = offsets.index_select(0, edge_owner)
        move = shifts.index_select(0, edge_owner)
        edges = torch.arange(nedges, device=self.device) + move
        return Batch(self.x.index_select(0, nodes), sizes, owner,
                     self.deg.index_select(0, nodes), self.row.index_select(0, edges)-delta,
                     self.col.index_select(0, edges)-delta, self.rev.index_select(0, edges)-move,
                     None if self.y is None else self.y.index_select(0, order))

    def fixed(self):
        return [self.batch(np.arange(i, min(self.size, i+64), dtype=np.int64))
                for i in range(0, self.size, 64)]


class Update(nn.Module):
    def __init__(self, name, avg, norm, width):
        super().__init__()
        self.name = name
        if name == "gineps":
            self.eps = nn.Parameter(torch.zeros(()))
        if name == "pna":
            self.mix = op.PNA(width, avg)
        if name == "gat":
            self.mix = op.Attention(width, 0.)
        incoming = 2*width if name == "sage" else width
        self.update = nn.Sequential(nn.Linear(incoming, width), norm(width), nn.ReLU(),
                                    nn.Linear(width, width), norm(width), nn.ReLU())

    def reduce(self, x, b):
        if self.name == "gin0":
            return x + op.adjacent(x, b)
        if self.name == "gineps":
            return (1+self.eps)*x + op.adjacent(x, b)
        if self.name == "gcn":
            return op.gcn(x, b)
        if self.name == "sage":
            return torch.cat((x, op.adjacent(x, b)/b.deg[:, None]), dim=1)
        return self.mix(x, b)

    def forward(self, x, b):
        return self.update(self.reduce(x, b))


class Net(nn.Module):
    def __init__(self, name, index, train_avg):
        super().__init__()
        check(name in NEURAL and 0 <= index < len(GRID), "unknown network")
        extra, self.pool, setting = GRID[index]
        w, self.k = 48, (21 if extra else 4)
        self.lift = nn.Linear(self.k, w)
        norm = nn.BatchNorm1d if setting == "A" else nn.LayerNorm
        self.layers = nn.ModuleList([Update(name, train_avg, norm, w) for _ in range(4)])
        self.head = nn.Sequential(nn.Linear(5*w, w), nn.ReLU(), nn.Linear(w, 2))

    def forward(self, b):
        h = self.lift(b.x[:, :self.k])
        all_layers = [h]
        for layer in self.layers:
            h = layer(h, b)
            all_layers.append(h)
        pooled = op.graph_sum(torch.cat(all_layers, dim=1), b)
        scale = 100. if self.pool == "sum" else b.n[:, None]
        return self.head(pooled/scale)


def conf(device):
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    if str(device).startswith("cuda"):
        check(torch.cuda.is_available() and torch.cuda.device_count() == 1, "assigned GPU")
        check("RTX 6000D" in torch.cuda.get_device_name(0), "device model")


@torch.no_grad()
def predict(net, batches):
    net.eval()
    logits = torch.cat([net(b) for b in batches])
    check(torch.isfinite(logits).all().item(), "nonfinite network output")
    return logits


def evaluate(net, batches):
    logits = predict(net, batches)
    y = torch.cat([b.y for b in batches])
    correct = int((logits.argmax(1) == y).sum())
    loss = float(F.cross_entropy(logits.double(), y))
    return correct, loss, logits
