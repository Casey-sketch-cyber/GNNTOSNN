"""逐批累计全量统计，仅使用图结构、特征和坐标，不分析标签。"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from gnn2snn.config import INPUT_DIMS

from .datasets import SPLIT_SEED, SPLITS, features, load_split, mnist75_indices


@dataclass
class Moments:
    count: int = 0
    total: int = 0
    squares: int = 0
    low: int | None = None
    high: int | None = None

    def add(self, values: np.ndarray):
        self.count += values.size
        self.total += int(values.sum())
        self.squares += int(values @ values)
        low, high = int(values.min()), int(values.max())
        self.low = low if self.low is None else min(low, self.low)
        self.high = high if self.high is None else max(high, self.high)

    def report(self):
        mean = self.total / self.count
        return {
            "mean": mean,
            "std": max(0, self.squares / self.count - mean**2) ** 0.5,
            "min": self.low,
            "max": self.high,
        }


def count_one_way(src: np.ndarray, dst: np.ndarray, n: int) -> int:
    # 节点编号在整个 batch 唯一。先排序，避免建立 N×N 的稠密表。
    edges = np.sort(src * n + dst)
    reverse = dst * n + src
    positions = np.searchsorted(edges, reverse)
    in_bounds = positions < len(edges)
    matched = np.count_nonzero(edges[positions[in_bounds]] == reverse[in_bounds])
    return len(edges) - int(matched)


def measure(root: Path, name: str) -> dict:
    nodes, edges, incoming, outgoing = (Moments() for _ in range(4))
    one_way = loops = zero = 0
    counts = {}
    pos_min, pos_max = float("inf"), -float("inf")
    for split in SPLITS:
        ds = load_split(root, name, split, raw=True)
        counts[split] = len(ds)
        for batch in DataLoader(ds, batch_size=256, exclude_keys=["edge_attr", "y"]):
            n = batch.num_nodes
            src, dst = batch.edge_index.long().numpy()
            if not np.array_equal(batch.batch.numpy()[src], batch.batch.numpy()[dst]):
                raise ValueError("存在跨图边")
            ins = np.bincount(dst, minlength=n).astype(np.int64)
            outs = np.bincount(src, minlength=n).astype(np.int64)
            ptr = batch.ptr.numpy()
            nodes.add(np.diff(ptr))
            edges.add(np.add.reduceat(outs, ptr[:-1]))
            incoming.add(ins)
            outgoing.add(outs)
            zero += int(np.count_nonzero(ins == 0))
            one_way += count_one_way(src, dst, n)
            loops += int(np.unique(src[src == dst]).size)
            if name != "pascalvoc-sp":
                pos_min = min(pos_min, batch.pos.min().item())
                pos_max = max(pos_max, batch.pos.max().item())
            x = features(batch, name)
            if x.shape != (n, INPUT_DIMS[name]) or not torch.isfinite(x).all():
                raise ValueError(f"{name} 输入无效")
    result = {
        "graphs": counts,
        "input_dim": INPUT_DIMS[name],
        "nodes": nodes.total,
        "edges": edges.total,
        "nodes_per_graph": nodes.report(),
        "edges_per_graph": edges.report(),
        "in_degree": incoming.report(),
        "out_degree": outgoing.report(),
        "zero_in_degree_nodes": zero,
        "one_way_edges": one_way,
        "one_way_fraction": one_way / edges.total,
        "symmetric": one_way == 0,
        "nodes_with_self_loop": loops,
        "self_loop_fraction": loops / nodes.total,
    }
    if name != "pascalvoc-sp":
        result["raw_pos_range"] = [pos_min, pos_max]
        result["pos_divisor"] = 28 if name == "mnist-75" else 1
    if name == "mnist-75":
        result["original_graphs"] = {"train": 60_000, "test": 10_000}
        result["split_seed"] = SPLIT_SEED
        result["indices_sha256"] = {
            split: hashlib.sha256(ids.tobytes()).hexdigest()
            for split, ids in zip(("train", "val"), mnist75_indices(), strict=True)
        }
    return result
