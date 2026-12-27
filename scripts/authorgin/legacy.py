"""匹配作者公开实现与旧运行库定义，固定每格训练过程。"""
import math
from unittest.mock import patch

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from countgin.base import need


def legacy_folds(y):
    """0.20.2 对每类单独把同一个整数交给 KFold。"""
    out = np.full(len(y), -1, dtype=np.int32)
    for k in np.unique(y):
        loc = np.flatnonzero(y == k)
        need(len(loc) >= 10, "某类少于十张图")
        loc = np.random.RandomState(0).permutation(loc)
        for i, block in enumerate(np.array_split(loc, 10)):
            out[block] = i
    need((out >= 0).all(), "分折不完整")
    return out


def init_random(seed=0):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


def batch_order(train, size):
    return train[np.random.permutation(len(train))[:size]]


def old_bn(bn):
    bn.reset_running_stats()
    need(bn.affine, "BN 缺仿射参数")
    nn.init.uniform_(bn.weight)
    nn.init.zeros_(bn.bias)


def create(cls, classes, dropout, device):
    # 在创建当时消耗随机数，与后续线性层保持正确的相对顺序。
    with patch.object(nn.BatchNorm1d, "reset_parameters", old_bn):
        net = cls(5, 2, 1, 64, classes, dropout, False, "average", "sum", device)
    return net.to(device)


def rate(epoch):
    need(1 <= epoch <= 350, "越界")
    return .01 * .5 ** ((epoch-1)//50)


class LegacyAdam:
    """旧 Adam 的偏差修正在步长内，eps 加在原始二阶矩的平方根上。"""
    def __init__(self, model):
        self.params = [v for k, v in model.named_parameters() if k != "eps" and v.requires_grad]
        self.m = [torch.zeros_like(p) for p in self.params]
        self.v = [torch.zeros_like(p) for p in self.params]
        self.steps = 0

    @torch.no_grad()
    def step(self, lr):
        self.steps += 1
        grads = [p.grad for p in self.params]
        torch._foreach_mul_(self.m, .9)
        torch._foreach_add_(self.m, grads, alpha=1-.9)
        torch._foreach_mul_(self.v, .999)
        torch._foreach_addcmul_(self.v, grads, grads, value=1-.999)
        denom = torch._foreach_sqrt(self.v)
        torch._foreach_add_(denom, 1e-8)
        scale = lr * math.sqrt(1-.999**self.steps)/(1-.9**self.steps)
        torch._foreach_addcdiv_(self.params, self.m, denom, value=-scale)


class Symmetric(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, adj):
        ctx.save_for_backward(adj)
        return torch.spmm(adj, x)

    @staticmethod
    def backward(ctx, grad):
        # 仅限已核验无向且方阵对称的邻接。
        return torch.spmm(ctx.saved_tensors[0], grad.contiguous()), None


class Average(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pool):
        ctx.save_for_backward(pool)
        return torch.spmm(pool, x)

    @staticmethod
    def backward(ctx, grad):
        pool = ctx.saved_tensors[0]
        return grad.index_select(0, pool.indices()[0])*pool.values()[:, None], None


def forward(net, batch):
    """保留上游模块、读出顺序与五次独立 dropout 调用。"""
    h, adj, pool, _ = batch
    layers = [h]
    for linear, norm in zip(net.mlps, net.batch_norms, strict=True):
        h = F.relu(norm(linear(Symmetric.apply(h, adj))))
        layers.append(h)
    result = 0
    for x, head in zip(layers, net.linears_prediction, strict=True):
        result = result+F.dropout(head(Average.apply(x, pool)), net.final_dropout,
                                  training=net.training)
    return result


def coo(indices, values, shape):
    return torch.sparse_coo_tensor(indices, values, shape, check_invariants=False,
                                   is_coalesced=True)


class Packed:
    """排列为每图局部行、列升序，含恰好一个自环。无重复坐标才可用。"""
    def __init__(self, data, device):
        self.n = data["n"].astype(np.int64)
        self.m = data["m"].astype(np.int64)
        self.device = device
        self.adj = torch.as_tensor(data["adj"], dtype=torch.long, device=device)
        self.y = torch.as_tensor(data["y"], dtype=torch.long, device=device)
        self.starts = np.cumsum(self.m)-self.m
        self.inverse = 1./self.n

    def batch(self, idx):
        n, m = self.n[idx], self.m[idx]
        n0, m0 = np.cumsum(n)-n, np.cumsum(m)-m
        N, M, b = int(n.sum()), int(m.sum()), len(idx)
        # 一次小拷贝，避免依赖 GPU 回读长度。顺序拼接保持 COO 有序。
        info = np.stack((idx, n, m, n0, self.starts[idx]-m0))
        ids, ns, ms, offsets, shifts = torch.as_tensor(info, device=self.device)
        grp = torch.arange(b, device=self.device)
        owners = torch.repeat_interleave(grp, ns, output_size=N)
        owner_e = torch.repeat_interleave(grp, ms, output_size=M)
        pos = torch.arange(M, device=self.device)+shifts.index_select(0, owner_e)
        coords = self.adj.index_select(1, pos)+offsets.index_select(0, owner_e)
        adj = coo(coords, torch.ones(M, device=self.device), (N, N))
        factor = torch.as_tensor(self.inverse[idx], dtype=torch.float32, device=self.device)
        pool = coo(torch.stack((owners, torch.arange(N, device=self.device))),
                   factor.index_select(0, owners), (b, N))
        return torch.ones((N, 1), device=self.device), adj, pool, self.y.index_select(0, ids)

    def evaluation(self, ids):
        return [self.batch(ids[i:i+64]) for i in range(0, len(ids), 64)]


def pack_one(n, edge):
    edge = np.asarray(edge)
    need(n > 0 and edge.shape[0] == 2 and edge.ndim == 2 and
         (edge >= 0).all() and (edge < n).all() and (edge[0] != edge[1]).all(),
         "边端点异常")
    order = np.sort(edge[0].astype(np.int64)*n+edge[1])
    need((np.diff(order) > 0).all() and
         np.array_equal(order, np.sort(edge[1].astype(np.int64)*n+edge[0])),
         "非简单无向图")
    rows = np.sort(np.r_[order, np.arange(n)*(n+1)])
    return np.stack((rows//n, rows % n)).astype(np.int32)


def packed_arrays(nodes, coords, labels):
    return dict(n=np.asarray(nodes, dtype=np.int32),
                m=np.array([x.shape[1] for x in coords], np.int32),
                adj=np.concatenate(coords, axis=1),
                y=np.asarray(labels, dtype=np.int64))


@torch.no_grad()
def validate(model, batches):
    model.eval()
    logits = torch.cat([forward(model, b) for b in batches])
    y = torch.cat([b[-1] for b in batches])
    return ((logits.argmax(dim=1) == y).sum(),
            F.cross_entropy(logits, y), torch.isfinite(logits).all())
