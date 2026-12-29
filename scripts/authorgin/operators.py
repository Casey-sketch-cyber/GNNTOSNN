"""无向图分段运算。反向按反向边重排，并列极值等分正负梯度。"""
import torch
from torch import nn
from torch.nn import functional as F

from countgin.network import Expand, Sum, segments


class Reduce(torch.autograd.Function):
    @staticmethod
    def forward(ctx, rows, lens, membership):
        ctx.save_for_backward(membership)
        return segments(rows, lens)

    @staticmethod
    def backward(ctx, grad):
        return grad.index_select(0, ctx.saved_tensors[0]), None, None


class Send(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, col, rev, lens):
        ctx.save_for_backward(rev, lens)
        return x.index_select(0, col)

    @staticmethod
    def backward(ctx, grad):
        rev, lens = ctx.saved_tensors
        return segments(grad.index_select(0, rev), lens), None, None, None


class Extreme(torch.autograd.Function):
    @staticmethod
    def forward(ctx, z, lengths, owner, mode):
        result = segments(z, lengths, mode)
        clean = torch.where(lengths[:, None] > 0, result, 0.)
        ctx.save_for_backward(z, clean, owner, lengths)
        return clean

    @staticmethod
    def backward(ctx, grad):
        z, value, owner, lengths = ctx.saved_tensors
        hits = (z == value.index_select(0, owner)).to(grad.dtype)
        denom = segments(hits, lengths).clamp_min(1)
        return hits*(grad/denom).index_select(0, owner), None, None, None


def send(x, b):
    return Send.apply(x, b.col, b.rev, b.deg)


def receive(x, b):
    return Expand.apply(x, b.row, b.deg)


def aggregate(rows, b):
    return Reduce.apply(rows, b.deg, b.row)


def adjacent(x, b):
    return Sum.apply(x, b.col, b.deg)


def graph_sum(x, b):
    return Reduce.apply(x, b.n, b.owner)


def graph_expand(x, b):
    return Expand.apply(x, b.owner, b.n)


def gcn(x, b):
    scale = (b.deg[:, None].to(x.dtype)+1).rsqrt()
    h = x*scale
    return (h+adjacent(h, b))*scale


class Attention(nn.Module):
    """四头 GAT。分母和稳定平移均含自身。"""
    def __init__(self, w, p):
        super().__init__()
        self.proj = nn.Linear(w, w, bias=False)
        self.a = nn.Parameter(torch.empty(2, 4, w//4))
        self.bias = nn.Parameter(torch.zeros(w))
        nn.init.xavier_uniform_(self.a)
        self.dropout = p

    def forward(self, x, b):
        h = self.proj(x).view(len(x), 4, -1)
        sender = (h*self.a[0]).sum(-1)
        center = (h*self.a[1]).sum(-1)
        e = F.leaky_relu(send(sender, b)+receive(center, b), .2)
        root = F.leaky_relu(sender+center, .2)
        with torch.no_grad():
            peak = torch.where(b.deg[:, None] > 0, segments(e, b.deg, "max"), root)
            peak = torch.maximum(peak, root)
        other = (e-peak.index_select(0, b.row)).exp()
        own = (root-peak).exp()
        norm = (own+aggregate(other, b)).clamp_min(1.e-10)
        own = F.dropout(own/norm, self.dropout, self.training)
        other = F.dropout(other/receive(norm, b), self.dropout, self.training)
        values = send(h.flatten(1), b).view(-1, 4, h.size(2))
        result = aggregate((values*other[:, :, None]).flatten(1), b)
        return result+(h*own[:, :, None]).flatten(1)+self.bias


class PNA(nn.Module):
    """四塔，塔内混合四项统计和三种度尺度，再混合各塔表示。"""
    def __init__(self, width, avg):
        super().__init__()
        self.average = max(avg, 1.e-6)
        self.msg = nn.Linear(width, width)
        d = width//4
        self.weight = nn.Parameter(torch.empty(4, 13*d, d))
        self.bias = nn.Parameter(torch.zeros(4, d))
        nn.init.uniform_(self.weight, -(13*d)**-.5, (13*d)**-.5)
        self.mix = nn.Linear(width, width)

    def forward(self, x, b):
        z = send(self.msg(x), b)
        degree = b.deg[:, None].to(z.dtype)
        denom = degree.clamp_min(1)
        mean = aggregate(z, b)/denom
        var = aggregate(z.square(), b)/denom-mean.square()
        std = (var.clamp_min(0)+1e-5).sqrt()
        low = Extreme.apply(z, b.deg, b.row, "min")
        high = Extreme.apply(z, b.deg, b.row, "max")
        stats = torch.stack((mean, std, low, high), dim=1)
        stats = torch.where(degree[:, :, None] > 0, stats, 0.)
        factor = (degree.log1p()/self.average).clamp(.25, 4.)[:, :, None]
        all_stats = torch.cat((x[:, None], stats, stats*factor, stats/factor), dim=1)
        inputs = all_stats.view(len(x), 13, 4, -1).permute(2, 0, 1, 3).flatten(2)
        tower = torch.bmm(inputs, self.weight).transpose(0, 1)+self.bias
        return self.mix(F.relu(tower).flatten(1))


class Gated(nn.Module):
    """定向边状态生成按接收端、通道分别归一的门。"""
    def __init__(self, w, last):
        super().__init__()
        self.features = nn.Linear(w, w*4)
        self.edge = nn.Linear(w, w)
        self.norm = None if last else nn.BatchNorm1d(w)

    def forward(self, x, state, b):
        a, msg, s, t = self.features(x).chunk(4, dim=1)
        pre = self.edge(state)+send(s, b)+receive(t, b)
        gate = pre.sigmoid()
        value = aggregate(gate*send(msg, b), b)/(aggregate(gate, b)+1.e-6)
        updated = None if self.norm is None else state+F.relu(self.norm(pre))
        return a+value, updated


def kernel_attention(q, k, v, b):
    """按图计算 Q(K^T V) / Q(K^T 1)，不跨图混合。"""
    q, k = F.elu(q)+1., F.elu(k)+1.
    n, heads, dim = q.shape
    kv = (k.unsqueeze(-1)*v.unsqueeze(-2)).flatten(1)
    m = graph_expand(graph_sum(kv, b), b).view(n, heads, dim, dim)
    base = graph_expand(graph_sum(k.flatten(1), b), b).view(n, heads, dim)
    return (q.unsqueeze(-1)*m).sum(-2)/(q*base).sum(-1, keepdim=True).clamp_min(1.e-6)


class GraphTransformer(nn.Module):
    """并联归一化 GCN 与同一图内的全局核注意力，配残差前馈层。"""
    def __init__(self, w, p):
        super().__init__()
        self.local = nn.Linear(w, w)
        self.norm = nn.LayerNorm(w)
        self.proj = nn.Linear(w, 3*w)
        self.heads = w//8
        self.q = nn.LayerNorm(8)
        self.k = nn.LayerNorm(8)
        self.out = nn.Linear(w, w)
        self.ffn = nn.Sequential(nn.LayerNorm(w), nn.Linear(w, w*2), nn.GELU(),
                                 nn.Dropout(p), nn.Linear(w*2, w))
        self.drop = nn.Dropout(p)

    def forward(self, x, b):
        y = self.norm(x)
        q, k, v = self.proj(y).view(len(y), 3, self.heads, -1).unbind(1)
        attn = kernel_attention(self.q(q), self.k(k), v, b)
        fused = self.local(gcn(y, b))+self.out(attn.flatten(1))
        x = x+self.drop(fused)
        return x+self.drop(self.ffn(x))
