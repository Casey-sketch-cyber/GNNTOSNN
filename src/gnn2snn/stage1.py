"""阶段 1。训练、校准、验证的划分入口和固定建图。"""
import hashlib
import torch
from torch_geometric.data import Data, Batch
from gnn2snn.graphs import load_split
from gnn2snn.teachers.state import sha256


def graphs(root, dataset, split):
    if split not in ("train", "val"):
        raise ValueError(split)
    return load_split(root, dataset, split)


def order(n, seed):
    return torch.randperm(n, generator=torch.Generator().manual_seed(seed))


def indices(n):
    cal = [order(n, c)[:256] for c in range(3)]
    debug = order(n, 100)
    return cal, debug[~torch.isin(debug, torch.cat(cal))][:1000]


def digest(ids):
    return hashlib.sha256(ids.numpy().astype("<i8").tobytes()).hexdigest()


def batch_of(ds, ids, device, dtype, labels=False):
    items = [ds[int(i)] for i in ids]
    batch = Batch.from_data_list([Data(x=g.x, edge_index=g.edge_index) for g in items])
    batch.x = batch.x.to(dtype)
    if labels:
        batch.y = torch.cat([g.y for g in items])
    return batch.to(device)


def noise(n, split, i):
    return torch.randn(n, generator=torch.Generator().manual_seed(i + 100000 * (split == "val")))


def edges(pos, split, i, s):
    n = len(pos)
    k = (8 + s * noise(n, split, i)).round().clamp(0, min(20, n-1))
    d = (pos.double()[:, None] - pos.double()).square().sum(-1)
    d.fill_diagonal_(torch.inf)
    rank = d.argsort(stable=True)
    dst, j = torch.where(torch.arange(n) < k[:, None])
    return torch.stack((rank[dst, j], dst))


def degree(batch):
    return torch.bincount(batch.edge_index[1], minlength=len(batch.x))


def limits(d):
    std, mean = torch.std_mean(d.double(), correction=0)
    if not std:
        return d.new_empty(0)
    return mean + std * mean.new_tensor([-.75, .25, 1.25])


def groups(batch, bounds, c, split, ids):
    g = torch.bucketize(degree(batch), bounds)
    pieces = g.split(batch.ptr.diff().tolist())
    base = 1000000 * c + {"train": 0, "val": 100000}[split]
    perm = torch.cat([p[order(len(p), base + int(i))] for p, i in zip(pieces, ids, strict=True)])
    return {"channel": None, "degree": g, "random": perm}


class Built:
    def __init__(self, ds, path, expected):
        if sha256(path) != expected:
            raise ValueError(path)
        self.ds = ds
        self.edges, self.ptr = torch.load(path, weights_only=True)
        if len(self.ptr) != len(ds) + 1:
            raise ValueError("图数不符")

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        graph = self.ds[i]
        graph.edge_index = self.edges[:, self.ptr[i]:self.ptr[i+1]]
        return graph
