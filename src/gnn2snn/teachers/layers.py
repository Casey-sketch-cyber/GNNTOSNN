"""有向图的消息传递。edge_index 的两行依次为发送端和接收端。"""

import torch
from torch import Tensor, nn
from torch_geometric.nn import GCNConv, GINConv
from torch_geometric.utils import degree


def incoming_sum(x: Tensor, edges: Tensor) -> Tensor:
    src, dst = edges
    return torch.zeros_like(x).index_add_(-2, dst, x.index_select(-2, src))


def gcn_aggregate(x: Tensor, edges: Tensor) -> Tensor:
    """DGL GraphConv(norm='both')，不改变已有边，也不补自环。"""
    src, dst = edges
    out_scale = degree(src, x.size(-2), dtype=x.dtype).clamp_min_(1).rsqrt_()
    in_scale = degree(dst, x.size(-2), dtype=x.dtype).clamp_min_(1).rsqrt_()
    return incoming_sum(x * out_scale[:, None], edges) * in_scale[:, None]


class GCNBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.linear = nn.Linear(d, d)
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)
        self.bn = nn.BatchNorm1d(d)
        self.relu = nn.ReLU()

    def forward(self, x: Tensor, edges: Tensor) -> Tensor:
        h = self.linear(gcn_aggregate(x, edges))
        return x + self.relu(self.bn(h))


class GINBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.mlp = nn.Sequential(
            nn.Linear(d, d),
            nn.BatchNorm1d(d),
            nn.ReLU(),
            nn.Linear(d, d),
            nn.BatchNorm1d(d),
            nn.ReLU(),
        )

    def forward(self, x: Tensor, edges: Tensor) -> Tensor:
        h = (1 + self.eps) * x + incoming_sum(x, edges)
        return x + self.mlp(h)


class MoNetBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.mu = nn.Parameter(torch.empty(3, 2))
        self.inv_sigma = nn.Parameter(torch.ones(3, 2))
        self.fc = nn.Linear(d, 3 * d, bias=False)
        self.bn = nn.BatchNorm1d(d)
        self.relu = nn.ReLU()
        self.bias = nn.Parameter(torch.zeros(d))
        nn.init.xavier_normal_(self.fc.weight, gain=nn.init.calculate_gain("relu"))
        nn.init.normal_(self.mu, std=0.1)
        self.proj = nn.Sequential(nn.Linear(2, 2), nn.Tanh())

    def forward(self, x: Tensor, edges: Tensor) -> Tensor:
        src, dst = edges
        inv = (degree(dst, x.size(-2), dtype=x.dtype) + 1).rsqrt()
        u = self.proj(torch.stack((inv[src], inv[dst]), dim=1))
        delta = (u[:, None, :] - self.mu) * self.inv_sigma
        weights = (-0.5 * delta.square().sum(dim=-1)).exp()
        h = self.fc(x).unflatten(-1, (3, x.size(-1)))
        messages = h.index_select(-3, src) * weights.unsqueeze(-1)
        agg = torch.zeros_like(h).index_add_(-3, dst, messages).sum(dim=-2)
        return x + self.relu(self.bn(agg)) + self.bias


class PositiveNeighbors(nn.Module):
    """不改变自己这一项，邻居消息等价于所有边特征为零的 GINEConv。"""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv
        self.gate = nn.ReLU()

    def forward(self, x, edge_index):
        return self.conv((self.gate(x), x), edge_index)


class PlusBlock(nn.Module):
    """GNN+ 无边特征版，注意 GIN+ 的外层 ReLU 前没有 BN。"""

    def __init__(self, model: str, d: int, dropout: float):
        super().__init__()
        if model == "gcn_plus":
            self.conv = GCNConv(d, d, bias=True)
            self.pre = nn.BatchNorm1d(d)
        elif model == "gin_plus":
            mlp = nn.Sequential(nn.Linear(d, d), nn.ReLU(), nn.Linear(d, d))
            self.conv = PositiveNeighbors(GINConv(mlp, eps=0, train_eps=False))
            self.pre = nn.Identity()
        else:
            raise ValueError(model)
        self.act = nn.Sequential(nn.ReLU(), nn.Dropout(dropout))
        self.norm1 = nn.BatchNorm1d(d)
        self.ff = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(2 * d, d),
            nn.Dropout(dropout),
        )
        self.norm2 = nn.BatchNorm1d(d)

    def forward(self, x: Tensor, edges: Tensor) -> Tensor:
        h = self.norm1(x + self.act(self.pre(self.conv(x, edges))))
        return self.norm2(h + self.ff(h))
