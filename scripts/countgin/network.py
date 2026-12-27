"""05b 配对架构。邻接是无向简单图，按行分段，反传使用其对称性。"""
import torch
from torch import nn

from .base import DATA, need
from .spec import WIDTH, architecture


def segments(x, lengths, how="sum"):
    return torch.segment_reduce(x, how, lengths=lengths, unsafe=True, initial=0 if how == "sum" else None)


def gather_sum(x, col, lengths):
    return segments(x.index_select(0, col), lengths)


class Sum(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, col, lengths):
        ctx.save_for_backward(col, lengths)
        return gather_sum(x, col, lengths)

    @staticmethod
    def backward(ctx, grad):
        col, lengths = ctx.saved_tensors
        return gather_sum(grad, col, lengths), None, None


class Pool(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lengths, owner):
        ctx.save_for_backward(owner)
        return segments(x.double(), lengths).to(x.dtype)

    @staticmethod
    def backward(ctx, grad):
        (owner,) = ctx.saved_tensors
        return grad.index_select(0, owner), None, None


class Expand(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, owner, lengths):
        ctx.save_for_backward(lengths)
        return x.index_select(0, owner)

    @staticmethod
    def backward(ctx, grad):
        (lengths,) = ctx.saved_tensors
        return segments(grad, lengths), None, None


def adjacent(x, b):
    return Sum.apply(x, b.neighbor, b.lengths)


def mean_adjacent(x, b):
    # 先在双精度做分段和及除法，防止同一常数在大度节点处的舍入暴露度数。
    return (adjacent(x.double(), b)/b.degree.clamp_min(1)).to(x.dtype)


def pool(x, b):
    return Pool.apply(x, b.sizes, b.membership)


def global_degree(x, b):
    means = pool(x*b.degree, b)/b.total.clamp_min(1)
    return b.degree*Expand.apply(means, b.membership, b.sizes)


def multi(x, b, avg):
    z = x.index_select(0, b.neighbor)
    mean = segments(z, b.lengths)/b.degree.clamp_min(1)
    second = segments(z.square(), b.lengths)/b.degree.clamp_min(1)
    sd = ((second-mean.square()).clamp_min(0)+1e-5).sqrt()
    raw = torch.cat([mean, sd, segments(z, b.lengths, "min"),
                     segments(z, b.lengths, "max")], dim=1)
    values = torch.where(b.degree > 0, raw, 0.)
    scale = torch.where(b.degree > 0, b.degree.log1p()/avg, 1.)
    return torch.cat([values, values*scale, values/scale], dim=1)


class Block(nn.Module):
    def __init__(self, kind, width, avg):
        super().__init__()
        self.kind, self.avg = kind, avg
        if kind == "pna":
            self.send = nn.Linear(width, WIDTH)
            width += 12*WIDTH
        elif kind == "sage":
            width *= 2
        layers = [nn.Linear(width, WIDTH), nn.BatchNorm1d(WIDTH), nn.ReLU()]
        if kind in ("gin", "mean", "broadcast", "deepsets"):
            layers += [nn.Linear(WIDTH, WIDTH), nn.BatchNorm1d(WIDTH), nn.ReLU()]
        self.transform = nn.Sequential(*layers)

    def forward(self, x, b):
        if self.kind in ("gin", "linear"):
            a = x+adjacent(x, b)
        elif self.kind == "mean":
            a = x+mean_adjacent(x, b)
        elif self.kind == "gcn":
            w = (b.degree+1).rsqrt()
            a = w*(w*x+adjacent(w*x, b))
        elif self.kind == "sage":
            a = torch.cat([x, mean_adjacent(x, b)], 1)
        elif self.kind == "pna":
            a = torch.cat([x, multi(self.send(x), b, self.avg)], 1)
        elif self.kind == "deepsets":
            a = x
        elif self.kind == "broadcast":
            a = x+global_degree(x, b)
        else:
            raise ValueError(self.kind)
        return self.transform(a)


class Classifier(nn.Module):
    def __init__(self, key, method, width, dropout, degree_log):
        super().__init__()
        block, self.with_d, self.read_sum, self.switched = architecture(method)
        self.norm = DATA[key][3]
        need(degree_log >= 0, "度数均值")
        self.layers = nn.ModuleList([Block(block, w, max(degree_log, 1.e-7))
                                     for w in (width, WIDTH, WIDTH)])
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(width+3*WIDTH, DATA[key][2]))

    def forward(self, b):
        states = [b.h]
        for layer in self.layers:
            states.append(layer(states[-1], b))
        z = pool(torch.cat(states, dim=-1).double(), b)
        z = z/self.norm if self.read_sum else z/b.sizes[:, None]
        return self.head(z.to(b.h.dtype))
