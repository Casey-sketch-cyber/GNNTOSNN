"""复用上游 GraphCNN.forward。只向量化特征、邻接与池化输入的拼装。"""
from types import SimpleNamespace

import numpy as np
import torch

from countgin.base import need
from . import legacy


def _pool(batch):
    return batch[0].pool


def _adj(batch):
    return batch[0].adj


def attach(net):
    net._GraphCNN__preprocess_graphpool = _pool
    net._GraphCNN__preprocess_neighbors_sumavepool = _adj
    return net


def forward(net, batch):
    x, adj, pool, _ = batch
    return net([SimpleNamespace(node_features=x, adj=adj, pool=pool)])


def pack_one(n, edges):
    legacy.pack_one(n, edges)  # 严格核对对称、无重边、自环和越界。
    return np.asarray(edges, np.int32)


def sparse(ij, values, shape):
    return torch.sparse_coo_tensor(ij, values, shape, check_invariants=False,
                                   is_coalesced=False)


class Raw(legacy.Packed):
    """保留 NetworkX 遍历顺序的双向边，不排序，整批最后统一添加对角。"""
    def batch(self, idx):
        n, m = self.n[idx], self.m[idx]
        n0, m0 = np.cumsum(n)-n, np.cumsum(m)-m
        N, M, b = int(n.sum()), int(m.sum()), len(idx)
        ptr = np.stack((idx, n, m, n0, self.starts[idx]-m0))
        ids, ns, ms, offsets, shifts = torch.as_tensor(ptr, device=self.device)
        grp = torch.arange(b, device=self.device)
        owners = torch.repeat_interleave(grp, ns, output_size=N)
        owner_e = torch.repeat_interleave(grp, ms, output_size=M)
        pos = torch.arange(M, device=self.device)+shifts.index_select(0, owner_e)
        coords = self.adj.index_select(1, pos)+offsets.index_select(0, owner_e)
        all_nodes = torch.arange(N, device=self.device)
        full = torch.cat((coords, all_nodes.expand(2, -1)), dim=1)
        adj = sparse(full, torch.ones(M+N, device=self.device), (N, N))
        factor = torch.as_tensor(self.inverse[idx], dtype=torch.float32, device=self.device)
        membership = torch.stack((owners, all_nodes), dim=1).T
        pool = sparse(membership, factor.index_select(0, owners), (b, N))
        return torch.ones((N, 1), device=self.device), adj, pool, self.y.index_select(0, ids)


@torch.no_grad()
def evaluate(model, batches):
    model.eval()
    logits = torch.cat([forward(model, b) for b in batches])
    y = torch.cat([b[-1] for b in batches])
    return ((logits.argmax(dim=1) == y).sum(),
            torch.nn.functional.cross_entropy(logits, y), torch.isfinite(logits).all())


def create(cls, classes, drop, device):
    return attach(legacy.create(cls, classes, drop, device))


def to_double(batch):
    return tuple(v.double() for v in batch[:3])+(batch[-1],)


def check_raw(ref, candidate):
    for x, y in zip(ref, candidate, strict=True):
        need(x.shape == y.shape and x.dtype == y.dtype and x.layout == y.layout
             and x.device == y.device, "批输入元数据")
        if x.is_sparse:
            need(x.is_coalesced() == y.is_coalesced()
                 and torch.equal(x._indices(), y._indices())
                 and torch.equal(x._values(), y._values()), "稀疏坐标、次序、特征或合并标志")
        else:
            need(torch.equal(x, y), "特征或标签")
