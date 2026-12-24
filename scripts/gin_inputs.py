"""04e 的 CIFAR10-SP 输入。导入 04c 的合批算子，先在开发集验证。"""
from hashlib import sha256
from pathlib import Path

import torch
from torch.utils.data import DataLoader as IndexLoader
from torch_geometric.loader import DataLoader

from batch_packed import Packed, equal_inputs, materialize
from gnn2snn.graphs import load_split
from gnn2snn.teachers.state import sha256 as file_hash

DATASET = "cifar10-sp"
SIZES = {"train": 45000, "val": 5000, "test": 10000}


def digest(tensor):
    return sha256(tensor.cpu().contiguous().numpy().tobytes()).hexdigest()


def devdata(data, split):
    if split not in ("train", "val"):
        raise ValueError("开发阶段只允许训练和验证")
    ds = load_split(data, DATASET, split)
    if len(ds) != SIZES[split]:
        raise ValueError("划分大小不符")
    return ds


def packed(ds):
    if ds._indices is not None or any(not torch.equal(ds.slices["x"], ds.slices[k])
                                     for k in ("pos",)):
        raise ValueError("需使用原始全量划分和相同的坐标切片")
    tmp = materialize(ds)
    if tmp._data.y.numel() != len(ds):
        raise ValueError("只支持每图一个标签")
    tmp._data.y = tmp._data.y.reshape(-1)
    return Packed.from_dataset(tmp)


def make_loader(items, batch_size, generator=None, pin=True):
    kwargs = dict(batch_size=batch_size, generator=generator, shuffle=generator is not None,
                  num_workers=0, pin_memory=pin)
    if isinstance(items, Packed):
        return IndexLoader(range(len(items)), collate_fn=items, **kwargs)
    return DataLoader(items, **kwargs)


def parity(ds, mode, size, seed=8135):
    original = torch.get_rng_state()
    gen = torch.Generator().manual_seed(seed) if mode == "train" else None
    copy = torch.Generator().manual_seed(seed) if gen is not None else None
    other = packed(ds)
    ref = iter(make_loader(ds, size, gen, False))
    after_ref = torch.get_rng_state()
    torch.set_rng_state(original)
    fast = iter(make_loader(other, size, copy, False))
    if not torch.equal(after_ref, torch.get_rng_state()):
        raise ValueError("迭代器改变随机数")
    count, examples, order = 0, 0, sha256()
    for batch, comparison in zip(ref, fast, strict=True):
        equal_inputs(batch, comparison)
        count += 1
        examples += batch.num_graphs
        order.update(batch.x[batch.ptr[:-1]].contiguous().numpy().tobytes())
        order.update(batch.y.contiguous().numpy().tobytes())
    if (examples != len(ds) or not torch.equal(after_ref, torch.get_rng_state())
            or (gen is not None and not torch.equal(gen.get_state(), copy.get_state()))):
        raise ValueError("图数或采样随机状态不同")
    return dict(split=mode, batch=size, examples=examples, batches=count,
                order=order.hexdigest(), global_rng=digest(after_ref),
                shuffle=digest(gen.get_state()) if gen is not None else None)


def check_inputs(data: Path):
    before = torch.get_rng_state()
    torch.manual_seed(9027)
    output = []
    for split in ("train", "val"):
        ds = devdata(data, split)
        key = file_hash(data / "CIFAR10" / "processed" / (split + "_data.pt"))
        for n in (16, 128):
            output.append({**parity(ds, split, n), "file": key})
        del ds
    torch.set_rng_state(before)
    return output
