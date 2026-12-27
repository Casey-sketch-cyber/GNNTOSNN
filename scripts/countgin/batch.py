"""无填充批。每批为若干互不相连的图，每图可变长；不提供图号作为输入。"""
from typing import NamedTuple

import numpy as np
import torch

from .base import BINS, CUTS, TAGS, need
from .graphs import degrees
from .spec import BATCH


class GraphBatch(NamedTuple):
    h: torch.Tensor
    sizes: torch.Tensor
    membership: torch.Tensor
    neighbor: torch.Tensor
    lengths: torch.Tensor
    degree: torch.Tensor
    total: torch.Tensor
    target: torch.Tensor | None


def node_features(key, categories, deg):
    width = TAGS if key == "n1" else 1
    need(categories.min() >= 0 and categories.max() < width and np.all(deg >= 0), "输入范围")
    z = np.zeros((len(deg), width+1+BINS), np.float32)
    row = np.arange(len(deg))
    z[row, categories] = 1
    z[:, width] = np.log1p(deg.astype(np.float64))
    z[row, width+1+np.searchsorted(CUTS, deg, side="right")] = 1
    return z


def adjacency(edges, n, deg):
    src = np.concatenate((edges[1], edges[0]))
    dst = np.concatenate((edges[0], edges[1]))
    need(np.array_equal(np.bincount(dst, minlength=n), deg), "度数改变")
    # 邻居按编号排，固定浮点加法次序。指示只用于取片段。
    return src[np.lexsort((src, dst))]


def view_indices(ptr, order, dev):
    sizes = np.diff(ptr)[order]
    starts = np.cumsum(sizes, dtype=np.int64)-sizes
    shift = ptr[order]-starts
    meta = torch.from_numpy(np.stack((shift, sizes), axis=0)).to(dev)
    count = int(sizes.sum())
    owner = torch.repeat_interleave(meta[1], output_size=count)
    delta = meta[0].index_select(0, owner)
    idx = torch.arange(count, device=dev)+delta
    return meta[1], owner, idx, delta


class Bank:
    def __init__(self, pack, key, dev):
        self.dev = dev
        self.ptr = pack["ptr"].astype(np.int64)
        self.eptr = 2*pack["eptr"].astype(np.int64)
        self.count = len(self.ptr)-1
        n = int(self.ptr[-1])
        degree = degrees(pack["edge"], n)
        self.degree_mean = float(np.log1p(degree.astype(np.float64)).mean())
        self.deg = torch.from_numpy(degree.astype(np.int64)).to(dev)
        features = node_features(key, pack["colors"][0], degree)
        width = TAGS if key == "n1" else 1
        self.width = features.shape[1]
        self.z = torch.from_numpy(features).to(dev)
        self.base = self.z.clone()
        self.base[:, width:] = 0
        self.src = []
        for name in ("edge", "swap"):
            a = adjacency(pack[name], n, degree)
            self.src.append(torch.from_numpy(a.astype(np.int64)).to(dev))
        self.targets = torch.from_numpy(pack["y"].astype(np.int64)).to(dev) if "y" in pack else None

    def batch(self, order, with_d, switched):
        size, owner, ids, _ = view_indices(self.ptr, order, self.dev)
        total, edge_owner, columns, _ = view_indices(self.eptr, order, self.dev)
        offsets = self.ptr[order]-(np.cumsum(np.diff(self.ptr)[order])-np.diff(self.ptr)[order])
        offsets = torch.from_numpy(offsets).to(self.dev)
        neighbor = self.src[int(switched)].index_select(0, columns)-offsets.index_select(0, edge_owner)
        deg = self.deg.index_select(0, ids)
        h = (self.z if with_d else self.base).index_select(0, ids)
        targets = None
        if self.targets is not None:
            targets = self.targets.index_select(0, torch.from_numpy(order).to(self.dev))
        return GraphBatch(h, size, owner, neighbor, deg, deg.float()[:, None],
                          total.float()[:, None], targets)

    def batches(self, order, with_d, switched, batch_size=BATCH):
        for index in range(0, len(order), batch_size):
            yield self.batch(order[index:index+batch_size], with_d, switched)
