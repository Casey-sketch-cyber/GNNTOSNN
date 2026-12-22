"""只在 prepare 步骤下载。由 PyG 官方类处理和读取原始文件。"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.datasets import GNNBenchmarkDataset, LRGBDataset, MNISTSuperpixels

from gnn2snn.config import INPUT_DIMS

FOLDERS = {
    "mnist-sp": "MNIST",
    "cifar10-sp": "CIFAR10",
    "mnist-75": "MNISTSuperpixels",
    "pascalvoc-sp": "pascalvoc-sp",
}
SPLITS = ("train", "val", "test")
SPLIT_SEED = 42

# GNNPlus/encoder/voc_superpixels_encoder.py 的 VOCNodeEncoder 常数，出处见文档。
VOC_MEAN = torch.tensor(
    [
        0.45824501,
        0.43857411,
        0.40561178,
        0.067938097,
        0.065604292,
        0.065742709,
        0.65212941,
        0.62894762,
        0.60173863,
        0.27769071,
        0.26425251,
        0.23729359,
        193.44997,
        234.72206,
    ]
)
VOC_STD = torch.tensor(
    [
        0.25952947,
        0.25716761,
        0.27130592,
        0.054822665,
        0.054429270,
        0.054474957,
        0.26238337,
        0.26600540,
        0.27750680,
        0.25197381,
        0.24986187,
        0.26069802,
        117.68297,
        140.07195,
    ]
)


@lru_cache(maxsize=1)
def mnist75_indices() -> tuple[np.ndarray, np.ndarray]:
    """仅打乱成员归属，子集内部保留源数据顺序。哈希按小端 int64 计算。"""
    order = np.random.Generator(np.random.PCG64(SPLIT_SEED)).permutation(60_000)
    train, val = (np.sort(part).astype("<i8") for part in (order[5_000:], order[:5_000]))
    train.flags.writeable = val.flags.writeable = False
    return train, val


def features(graph: Data, name: str) -> torch.Tensor:
    x = graph.x.float()
    if name == "pascalvoc-sp":
        return (x - VOC_MEAN) / VOC_STD
    pos = graph.pos.float()
    if name == "mnist-75":
        pos = pos / 28.0
    return torch.cat((x.view(pos.size(0), -1), pos), dim=1)


class Inputs:
    def __init__(self, name: str):
        self.name = name

    def __call__(self, graph: Data) -> Data:
        x = features(graph, self.name)
        if x.shape[1] != INPUT_DIMS[self.name]:
            raise ValueError(f"{self.name} 的输入维数不符")
        return Data(x=x, edge_index=graph.edge_index.long(), y=graph.y.reshape(-1).long())


def raw_files(name: str) -> tuple[str, ...]:
    if name == "pascalvoc-sp":
        return tuple(f"{s}.pickle" for s in SPLITS)
    suffix = "" if name == "mnist-75" else "_v2"
    return (f"{FOLDERS[name]}{suffix}.pt",)


def load_split(root: Path, name: str, split: str, *, raw: bool = False):
    """raw 只保留原始输入供统计，仍使用相同的训练/验证划分。"""
    if split not in SPLITS:
        raise ValueError(split)
    folder = root / FOLDERS[name]
    for filename in raw_files(name):
        if not (folder / "raw" / filename).is_file():
            raise FileNotFoundError(f"{name} 未就绪，请先运行 scripts/prepare.py")
    transform = None if raw else Inputs(name)
    if name == "mnist-75":
        ds = MNISTSuperpixels(str(folder), train=split != "test", transform=transform)
        if split != "test":
            if len(ds) != 60_000:
                raise ValueError("MNIST-75 原始训练集应有 60000 张图")
            return ds.index_select(mnist75_indices()[int(split == "val")].tolist())
        return ds
    if name == "pascalvoc-sp":
        return LRGBDataset(str(root), "PascalVOC-SP", split=split, transform=transform)
    return GNNBenchmarkDataset(str(root), FOLDERS[name], split=split, transform=transform)
