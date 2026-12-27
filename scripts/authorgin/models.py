"""普通 GIN 及六个独立的神经对手。经典 GIN 配方单走上游路径。"""
import torch
from torch import nn
from torch.nn import functional as F

from countgin.base import need
from . import exact, operators as op
from .inputs import DIM
from .recipes import SIZES


class Block(nn.Module):
    def __init__(self, cfg, average, last):
        super().__init__()
        self.cfg = cfg
        w = cfg.width
        self.norm = nn.BatchNorm1d(w) if cfg.model != "gt" else None
        if cfg.model == "gin":
            self.net = nn.Sequential(nn.Linear(w, w), nn.BatchNorm1d(w), nn.ReLU(),
                                     nn.Linear(w, w))
            if cfg.learn_eps:
                self.epsilon = nn.Parameter(torch.zeros(1))
            else:
                self.register_buffer("epsilon", torch.zeros(1))
        elif cfg.model == "sage":
            self.net = nn.Linear(w*2, w)
        elif cfg.model == "gcn":
            self.net = nn.Linear(w, w)
        elif cfg.model == "gat":
            self.net = op.Attention(w, cfg.hidden_drop)
        elif cfg.model == "pna":
            self.net = op.PNA(w, average)
        elif cfg.model == "gated":
            self.net = op.Gated(w, last)
        elif cfg.model == "gt":
            self.net = op.GraphTransformer(w, cfg.hidden_drop)
        else:
            raise ValueError("未知层")

    def forward(self, x, b, edge):
        name = self.cfg.model
        if name == "gt":
            return self.net(x, b), None
        if name == "gin":
            out = self.net((1+self.epsilon)*x+op.adjacent(x, b))
        elif name == "gcn":
            out = self.net(op.gcn(x, b))
        elif name == "sage":
            avg = op.adjacent(x, b)/b.deg[:, None].clamp_min(1)
            out = self.net(torch.cat((x, avg), dim=1))
        elif name == "gated":
            out, edge = self.net(x, edge, b)
        else:
            out = self.net(x, b)
        out = self.norm(out)
        out = F.elu(out) if name == "gat" else F.relu(out)
        out = F.dropout(out, self.cfg.hidden_drop, self.training)
        return (x+out if self.cfg.residual else out), edge


class Competitor(nn.Module):
    def __init__(self, key, cfg, classes, avg):
        super().__init__()
        w = cfg.width
        self.cfg = cfg
        self.scale = SIZES[key]
        self.lift = nn.Sequential(nn.Linear(DIM[cfg.input], w), nn.BatchNorm1d(w), nn.ReLU())
        if cfg.model == "gated":
            self.init_edge = nn.Linear(2, w)
        self.blocks = nn.ModuleList(Block(cfg, avg, j == cfg.depth-1)
                                    for j in range(cfg.depth))
        n = w*(cfg.depth+1)
        if cfg.read == "layers":
            self.heads = nn.ModuleList(nn.Linear(w, classes) for _ in range(cfg.depth+1))
        else:
            dim = n*2+1 if cfg.read == "mom" else n
            self.head = nn.Sequential(nn.Linear(dim, w), nn.ReLU(), nn.Dropout(cfg.final_drop),
                                      nn.Linear(w, classes))

    def forward(self, b):
        x = self.lift(b.x[:, :DIM[self.cfg.input]])
        edge = None
        if self.cfg.model == "gated":
            degrees = b.x[:, 1:2]
            endpoints = torch.cat((degrees.index_select(0, b.col),
                                   degrees.index_select(0, b.row)), dim=1)
            edge = self.init_edge(endpoints)
        pieces = [x]
        for block in self.blocks:
            x, edge = block(x, b, edge)
            pieces.append(x)
        values = torch.cat(pieces, dim=1)
        s = op.graph_sum(values, b)
        count = b.n[:, None].to(values.dtype)
        if self.cfg.read == "sum":
            return self.head(s/self.scale)
        mean = s/count
        if self.cfg.read == "layers":
            return sum(F.dropout(head(z), self.cfg.final_drop, self.training)
                       for head, z in zip(self.heads, mean.chunk(len(pieces), dim=1), strict=True))
        if self.cfg.read == "mom":
            second = op.graph_sum(values.square(), b)/count
            sd = ((second-mean.square()).clamp_min(0)+1.e-5).sqrt()
            mean = torch.cat((mean, sd, count.log1p()), dim=1)
        return self.head(mean)


def build(cls, key, cfg, classes, avg, device):
    if cfg.author:
        need(cfg.model == "gin", "旧配方越界")
        return exact.create(cls, classes, cfg.final_drop, device)
    return Competitor(key, cfg, classes, avg).to(device)


def forward(model, b, cfg):
    return exact.forward(model, b) if cfg.author else model(b)
