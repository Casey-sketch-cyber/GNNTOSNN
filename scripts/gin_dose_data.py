"""04j · 在服务器分离 T、V 和 H。训练入口只接收已经核对过的 T、V。"""
import hashlib
import os
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch, InMemoryDataset

from batch_packed import Packed, equal_inputs, gather
from direct_export import read
from gin_fair import EVIDENCE, INPUT_SHA
from gin_inputs import digest, packed
from gin_noise import require
from gin_noise_sources import lf
from gnn2snn.graphs.datasets import Inputs
from gnn2snn.teachers.state import atomic_save, sha256, versions

SIZES = {"T": 40000, "V": 5000, "H": 5000}
SPLIT = 41027


def split_indices(y, per_class=500):
    labels = y.reshape(-1).cpu().numpy()
    require(labels.dtype.kind in "iu" and set(labels.tolist()) == set(range(10)), "训练类别不符")
    rng = np.random.Generator(np.random.PCG64(SPLIT))
    mask = np.zeros(len(labels), dtype=bool)
    for label in range(10):
        ids = np.flatnonzero(labels == label)
        require(len(ids) > per_class > 0, "该类别不够留出")
        rng.shuffle(ids)
        mask[ids[:per_class]] = True
    train, hold = [torch.from_numpy(np.flatnonzero(m)).long() for m in (~mask, mask)]
    require(len(hold) == 10*per_class and torch.equal(torch.cat((train, hold)).sort().values,
                                                      torch.arange(len(labels))), "划分覆盖错误")
    return train, hold


def subset(source, ids):
    # 全部 index_select，防止 torch.save 把其他图的共用 storage 一起序列化。
    xi, nodes, _ = gather(source.nodes, ids)
    ei, edges, _ = gather(source.edges, ids)
    return Packed(source.x.index_select(0, xi), source.edge.index_select(1, ei),
                  source.y.index_select(0, ids), nodes, edges)


def parity(ds, ids, data):
    convert = Inputs("cifar10-sp")
    fingerprint = hashlib.sha256()
    for start in range(0, len(ids), 128):
        selection = ids[start:start+128].tolist()
        reference = Batch.from_data_list([convert(ds.get(i)) for i in selection])
        batch = data(list(range(start, start+len(selection))))
        equal_inputs(reference, batch)
        for tensor in (batch.x, batch.edge_index, batch.y, batch.batch, batch.ptr):
            fingerprint.update(tensor.contiguous().numpy().tobytes())
    require(len(data) == len(ids), "分图数变化")
    return fingerprint.hexdigest()


def prepare(base, dest):
    require(lf(EVIDENCE) == INPUT_SHA, "输入凭据已变")
    source = read(EVIDENCE)
    require(source["versions"] == versions(), "与 04e 软件版本不符")
    dest.mkdir(mode=0o700, exist_ok=False)
    records = {}
    for split in ("train", "val"):
        sha, = {s["file"] for s in source["splits"] if s["split"] == split}
        path = base/"cache/gnntosnn-stage0/graphs/CIFAR10/processed"/(split+"_data.pt")
        require(path.resolve(strict=True) == path and sha256(path) == sha, "原输入指纹错误")
        ds = InMemoryDataset()
        ds.load(str(path))
        raw = packed(ds)
        require(len(raw) == (45000 if split == "train" else 5000), "原图数量错误")
        parts = (dict(zip(("T", "H"), split_indices(raw.y), strict=True))
                 if split == "train" else {"V": torch.arange(5000)})
        for name, ids in parts.items():
            dest_file = dest/(name+".pt")
            current = subset(raw, ids)
            require(len(current) == SIZES[name], "新划分数量错误")
            check = parity(ds, ids, current)
            atomic_save(vars(current), dest_file)
            records[name] = dict(source=sha, count=len(ids), indices=digest(ids), input=check,
                                 file=sha256(dest_file), nodes=len(current.x), edges=current.edge.size(1))
            # 只调整本次新生成的文件。封存 H 到所有确认模型通过重载。
            dest_file.chmod(0 if name == "H" else 0o400)
        require(sha256(path) == sha, "原文件变化")
    return dict(splits=records, seed=SPLIT, evidence=INPUT_SHA)


def checked(path: Path, record):
    require(path.resolve(strict=True) == path and sha256(path) == record["file"], "分离文件已变化")
    data = Packed(**torch.load(path, map_location="cpu", weights_only=True, mmap=True))
    require(len(data) == record["count"] and data.edge.size(1) == record["edges"]
            and len(data.x) == record["nodes"], "图、边或节点数错误")
    return data


def development(dest, prepared):
    require((dest/"H.pt").stat().st_mode & 0o777 == 0, "留出已开启，禁止训练")
    return tuple(checked(dest/(name+".pt"), prepared["splits"][name]) for name in ("T", "V"))


def unlock(dest, prepared, frozen, expected):
    require(frozen == expected and bool(frozen), "缺少封存凭据")
    path = dest/"H.pt"
    require(path.resolve(strict=True) == path and path.stat().st_uid == os.getuid()
            and path.stat().st_mode & 0o777 == 0, "留出已开启或路径无效")
    path.chmod(0o400)
    return checked(path, prepared["splits"]["H"])
