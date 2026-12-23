"""04c 工程测量。仅模拟 CIFAR10-SP 的分类字段，不供正式训练脚本导入。"""
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader as IndexLoader
from torch_geometric.data import Batch, Data, InMemoryDataset
from torch_geometric.loader import DataLoader

from gnn2snn.graphs.datasets import Inputs, features

MODES = ("original", "features", "packed")
FIELDS = ("x", "edge_index", "ptr", "batch", "y")
BATCH = 16


class Columns(InMemoryDataset):
    """模拟 PyG 训练文件中连存的图。边仍是每张图内的局部编号。"""

    def __init__(self, storage, pointers, transform=None):
        super().__init__(transform=transform)
        self.data = storage
        self.slices = pointers


def ptr(sizes):
    return torch.cat([sizes.new_zeros(1), sizes.cumsum(dim=0)])


def synthetic(count, seed):
    if count < 3:
        raise ValueError("至少三张图以覆盖空边、孤立节点和一般图")
    rng = torch.Generator().manual_seed(seed)
    sizes = torch.randint(86, 151, (count,), generator=rng)
    nodes = ptr(sizes)
    # 前两图分别无边、最后一个点孤立。超像素近邻只用于模拟不定长边表。
    active = sizes.clone()
    active[0] = 0
    active[1] -= 1
    ends = ptr(active*8)
    group = torch.repeat_interleave(active)
    src = torch.arange(len(group))-ptr(active).index_select(0, group)
    dst = (src[:, None]+torch.arange(1, 9)) % active.index_select(0, group)[:, None]
    edges = torch.stack((src.repeat_interleave(8), dst.flatten()))
    total = int(nodes[-1])
    data = Data(x=torch.randn(total, 3, generator=rng), pos=torch.rand(total, 2, generator=rng),
                edge_index=edges, y=torch.randint(10, (count,), generator=rng))
    return Columns(data, dict(x=nodes, pos=nodes, edge_index=ends, y=torch.arange(count+1)),
                   Inputs("cifar10-sp"))


def materialize(ds):
    data = ds._data
    x = features(data, "cifar10-sp")
    return Columns(Data(x=x, edge_index=data.edge_index.long(), y=data.y.long()),
                   {key: ds.slices[key] for key in ("x", "edge_index", "y")})


def gather(pointers, ids):
    """按图序返回原表中的行号、新批的指针、每一行所属的新图编号。"""
    start = pointers.index_select(0, ids)
    sizes = pointers.index_select(0, ids+1)-start
    dest = ptr(sizes)
    owner = torch.repeat_interleave(sizes)
    index = torch.arange(len(owner))+(start-dest[:-1]).index_select(0, owner)
    return index, dest, owner


@dataclass
class Packed:
    x: torch.Tensor
    edge: torch.Tensor
    y: torch.Tensor
    nodes: torch.Tensor
    edges: torch.Tensor

    @classmethod
    def from_dataset(cls, ds):
        data = ds._data
        if (ds.transform is not None or ds._indices is not None or data.x.ndim != 2
                or data.x.size(1) != 5 or data.y.shape != (len(ds),)
                or data.edge_index.ndim != 2 or data.edge_index.size(0) != 2
                or data.x.dtype != torch.float32 or data.edge_index.dtype != torch.long
                or data.y.dtype != torch.long or ds.slices["y"].dtype != torch.long
                or any(t.device.type != "cpu" for t in (data.x, data.edge_index, data.y, *ds.slices.values()))
                or not torch.equal(ds.slices["y"], torch.arange(len(ds)+1))):
            raise ValueError("只支持预先合并特征的 CPU 分类图")
        nodes, edges = ds.slices["x"], ds.slices["edge_index"]
        for values, limit in ((nodes, len(data.x)), (edges, data.edge_index.size(1))):
            if (values.dtype != torch.long or values.shape != (len(ds)+1,) or values[0] != 0
                    or values[-1] != limit or (values.diff() < 0).any()):
                raise ValueError("图边界错误")
        return cls(data.x, data.edge_index, data.y, nodes, edges)

    def __len__(self):
        return self.y.numel()

    def __call__(self, ids):
        if not len(ids):
            raise ValueError("空批次")
        ids = torch.as_tensor(ids)
        if ids.ndim != 1 or ids.dtype != torch.long or ids.device.type != "cpu":
            raise ValueError("图编号须是一维 CPU 长整数")
        xi, offsets, owner = gather(self.nodes, ids)
        ei, _, graph = gather(self.edges, ids)
        edge = self.edge.index_select(1, ei)
        edge += offsets.index_select(0, graph)
        return Batch(x=self.x.index_select(0, xi), edge_index=edge, batch=owner,
                     ptr=offsets, y=self.y.index_select(0, ids))


def loader(ds, generator):
    # 两边保留相同 DataLoader 和 RandomSampler 的随机数消耗，验证不传独立生成器。
    kw = dict(batch_size=BATCH, generator=generator, shuffle=generator is not None,
              num_workers=0, pin_memory=False)
    if isinstance(ds, Packed):
        return IndexLoader(range(len(ds)), collate_fn=ds, **kw)
    return DataLoader(ds, **kw)


def tensor_bytes(ds):
    if isinstance(ds, Packed):
        tensors = list(vars(ds).values())
    else:
        tensors = list(ds._data.to_dict().values())+list(ds.slices.values())
    # 每种表示单算。x 和 pos 的切分指针可能引用同一份存储。
    return sum({v.untyped_storage().data_ptr(): v.untyped_storage().nbytes()
                for v in tensors}.values())


def equal_inputs(original, other):
    if original.num_graphs != other.num_graphs:
        raise ValueError("图数不符")
    for k in FIELDS:
        a, b = original[k], other[k]
        if a.dtype != b.dtype or a.shape != b.shape or not torch.equal(a, b):
            raise ValueError(f"{k} 逐项比较失败")
