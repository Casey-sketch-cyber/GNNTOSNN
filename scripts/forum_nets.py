"""05a 九个普通网络。节点已包含顺序和父位置。所有输入均为同一 17 个点。"""
import math

import torch
from torch import nn
from torch.nn import functional as F

from forum_metrics import ORDER
from forum_features import NODE_NAMES
from forum_tree import N

NEURAL = ORDER[:9]
GRAPHICAL = NEURAL[:6]
WIDTH = 64
DEPTH = 3
HEADS = 4


def adjacency(parent, model):
    """行是接收者。根的父指针是占位符，不能重复计为自身边。"""
    if model not in GRAPHICAL:
        return None
    edges = F.one_hot(parent.long(), num_classes=N).float()
    edges[:, 0] = 0
    a = edges+edges.transpose(1, 2)
    if model in ("gcn", "gatv2"):
        a.diagonal(dim1=1, dim2=2).fill_(1.)
        if model == "gcn":
            scale = a.sum(-1, keepdim=True).rsqrt()
            a = a*scale*scale.transpose(1, 2)
        else:
            a = a.bool()
    if model in ("ginmean", "sage"):
        a = a/a.sum(-1, keepdim=True)
    return a


def bn_nodes(norm, x):
    return norm(x.flatten(0, 1)).view_as(x)


class NodeMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(WIDTH, WIDTH)
        self.bn = nn.BatchNorm1d(WIDTH)
        self.end = nn.Linear(WIDTH, WIDTH)

    def forward(self, x):
        return self.end(F.relu(bn_nodes(self.bn, self.proj(x))))


class Attention(nn.Module):
    """GATv2。先在通道向量上合并收发双方，经非线性后才得到各头注意力。"""
    def __init__(self):
        super().__init__()
        self.src = nn.Linear(WIDTH, WIDTH)
        self.dst = nn.Linear(WIDTH, WIDTH)
        self.att = nn.Parameter(torch.empty(HEADS, WIDTH//HEADS))
        nn.init.xavier_uniform_(self.att)
        self.bias = nn.Parameter(torch.zeros(WIDTH))

    def forward(self, x, a):
        b = x.shape[0]
        k = self.src(x).view(b, N, HEADS, -1).transpose(1, 2)
        q = self.dst(x).view(b, N, HEADS, -1).transpose(1, 2)
        z = F.leaky_relu(q.unsqueeze(3)+k.unsqueeze(2), negative_slope=.2)
        score = (z*self.att[None, :, None, None, :]).sum(-1)
        weights = score.masked_fill(~a[:, None, :, :], -torch.inf).softmax(-1)
        return (weights@k).transpose(1, 2).reshape_as(x)+self.bias


class MultiAggregation(nn.Module):
    """单塔 PNA，用四个统计与三个度尺度。消息为发送端线性变换。"""
    def __init__(self, degree_log):
        super().__init__()
        self.pre = nn.Linear(WIDTH, WIDTH)
        self.post = nn.Linear((4*3+1)*WIDTH, WIDTH)
        self.register_buffer("normalizer", torch.tensor(float(degree_log)))

    def forward(self, x, a):
        degree = a.sum(-1, keepdim=True)
        scale = degree.log1p()/self.normalizer
        z = self.pre(x)
        avg = a@z/degree
        std = ((a@z.square()/degree-avg.square()).relu()+1.e-5).sqrt()
        to_ignore = ~a.bool().unsqueeze(-1)
        nei = z.unsqueeze(1)
        low = nei.masked_fill(to_ignore, torch.inf).amin(2)
        high = nei.masked_fill(to_ignore, -torch.inf).amax(2)
        v = torch.cat((avg, std, low, high), dim=-1)
        return self.post(torch.cat((x, v, scale*v, v/scale), dim=-1))


class Block(nn.Module):
    def __init__(self, model, drop, degree_log):
        super().__init__()
        self.name = model
        if model in ("gin", "ginmean"):
            self.eps = nn.Parameter(torch.zeros(()))
            self.mix = NodeMLP()
        elif model == "gcn":
            self.mix = nn.Linear(WIDTH, WIDTH)
        elif model == "sage":
            self.mix = nn.Linear(2*WIDTH, WIDTH)
        elif model == "gatv2":
            self.mix = Attention()
        elif model == "pna":
            self.mix = MultiAggregation(degree_log)
        elif model == "sets":
            self.mix = NodeMLP()
        else:
            raise ValueError(model)
        self.norm = nn.BatchNorm1d(WIDTH)
        self.drop = nn.Dropout(drop)

    def forward(self, x, a):
        if self.name in ("gin", "ginmean"):
            v = self.mix((1.+self.eps)*x+a@x)
        elif self.name == "gcn":
            v = self.mix(a@x)
        elif self.name == "sage":
            v = self.mix(torch.cat((x, a@x), dim=-1))
        elif self.name == "sets":
            v = self.mix(x)
        else:
            v = self.mix(x, a)
        return x+self.drop(F.relu(bn_nodes(self.norm, v)))


class Classifier(nn.Module):
    def __init__(self, model, drop, degree_log):
        super().__init__()
        if model not in NEURAL or not (math.isfinite(degree_log) and degree_log > 0):
            raise ValueError("模型名或训练度统计无效")
        self.name = model
        self.projection = nn.Linear(len(NODE_NAMES), WIDTH)
        self.layers = nn.ModuleList()
        for _ in range(DEPTH):
            if model == "gru":
                layer = nn.GRU(WIDTH, WIDTH, batch_first=True)
            elif model == "transformer":
                layer = nn.TransformerEncoderLayer(
                    WIDTH, HEADS, 2*WIDTH, dropout=drop, activation="gelu",
                    batch_first=True, norm_first=True)
            else:
                layer = Block(model, drop, degree_log)
            self.layers.append(layer)
        self.drop = nn.Dropout(drop)
        self.readout = nn.Sequential(nn.Linear((DEPTH+1)*WIDTH, WIDTH),
                                     nn.ReLU(), nn.Dropout(drop), nn.Linear(WIDTH, 1))

    def forward(self, x, a):
        h = self.projection(x)
        pool = [h.mean(1)]
        for layer in self.layers:
            if self.name == "gru":
                h, _ = layer(h)
                pool.append(h[:, -1])
                h = self.drop(h)
            elif self.name == "transformer":
                h = layer(h)
                pool.append(h.mean(1))
            else:
                h = layer(h, a)
                pool.append(h.mean(1))
        return self.readout(torch.cat(pool, dim=-1)).squeeze(-1)
