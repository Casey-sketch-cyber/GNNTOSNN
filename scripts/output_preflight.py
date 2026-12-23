"""仅训练文件。校准和 CPU 复核只切出 x、pos 与 edge_index。"""
from argparse import Namespace
from pathlib import Path
from time import perf_counter

import torch
from torch_geometric.data import Data

import if_threshold_io as node
from attribution_io import finish, read, snapshot, start
from if_threshold import graph_hash
from output_records import (CPU, PLAN, SETS, historical, previous, sources)
from pool_threshold_io import base_record
from receiver_io import source_table, valid_hash
from gnn2snn.graphs.datasets import FOLDERS, features, load_split
from gnn2snn.stage1 import batch_of, digest
from gnn2snn.teachers.state import sha256


def train_file(root, name):
    folder = root/FOLDERS[name]/"processed"
    # 只查处理是否完成，禁止 PyG 因文件缺失而重建整个数据集。
    if not all((folder/f"{k}_data.pt").is_file() for k in ("train", "val", "test")):
        raise FileNotFoundError("已有划分不全，拒绝处理或下载")
    return folder/"train_data.pt"


class FeaturesOnly:
    """对固定的 PyG InMemoryDataset 取原始局部索引。连标签字段也不切片。"""

    def __init__(self, root, name):
        path = train_file(root, name)
        ds = load_split(root, name, "train", raw=True)
        if Path(ds.processed_paths[0]).resolve() != path.resolve():
            raise ValueError("训练输入来源错误")
        self.name, self.size = name, len(ds)
        self.columns = {k: (ds._data[k], ds.slices[k]) for k in ("x", "pos", "edge_index")}

    def __len__(self):
        return self.size

    def __getitem__(self, i):
        if not 0 <= i < self.size:
            raise IndexError(i)
        g = Data()
        for k, (value, ptr) in self.columns.items():
            g[k] = value.narrow(int(k == "edge_index"), int(ptr[i]), int(ptr[i+1]-ptr[i]))
        return Data(x=features(g, self.name), edge_index=g.edge_index.long())


def check_preflight(root, phase, commit):
    p = root/f"preflight-{phase}.json"
    r = read(p)
    if (r["spec"] != PLAN or r["commit"] != commit or r["phase"] != phase
            or set(r["inputs"]) != set(SETS) or r["teachers"] != sources()
            or not 0 < r["seconds"] < float("inf")):
        raise ValueError("预检来源或范围不符")
    for cell in SETS:
        v = r["inputs"][cell]
        rec = previous(cell, 41)
        valid_hash(v["train_sha256"])
        d = read(node.LOCK)[cell.split("/")[0]]
        if (v["indices_sha256"] != d["101" if phase == "101" else "100"]
                or v["calibration_sha256"] != d["calibration_sha256"]
                or v["cal_graph_sha256"] != [j["cal_graph_sha256"] for j in rec["rows"]]
                or len(v["input_sha256"]) != 2
                or phase != "101" and v["input_sha256"] != rec["input_sha256"]):
            raise ValueError("预检图索引或特征不符")
        for h in v["input_sha256"]:
            valid_hash(h)
        if phase != CPU:
            cpu = read(root/f"preflight-{CPU}.json")["inputs"][cell]
            if cpu["train_sha256"] != v["train_sha256"]:
                raise ValueError("预检以来训练文件改变")
    return r


@torch.no_grad()
def preflight(args, commit):
    path = args.out/f"preflight-{args.phase}.json"
    start(path)
    begin = perf_counter()
    inputs = {}
    # M 的旧表来自单精度执行。预检全程在 CPU 完成，不在核验前发起 CUDA 搜索。
    ctx = Namespace(**dict(vars(args), device="cpu", phase="100"))
    refs = sources()
    for ref in refs:
        cell, seed = ref["cell"], ref["seed"]
        name = cell.split("/")[0]
        old = previous(cell, seed)
        _, info = snapshot(ctx, cell, seed, torch.float)
        if (sha256(Path("configs")/(cell+".json")) != ref["config"]
                or info["versions"] != old["versions"] or info["commit"] != commit):
            raise ValueError("配置、软件或提交不一致")
        if cell not in inputs:
            data = FeaturesOnly(args.data, name)
            cal, ids = node.partition(name, len(data), args.phase)
            def graph(i):
                return graph_hash(batch_of(data, i, "cpu", torch.float))
            inputs[cell] = dict(train_sha256=sha256(train_file(args.data, name)),
                                indices_sha256=digest(ids), calibration_sha256=list(map(digest, cal)),
                                cal_graph_sha256=list(map(graph, cal)),
                                input_sha256=list(map(graph, ids.split(512))))
            del data
        _, base = base_record(cell, seed)
        for item, source in zip(old["rows"], base["rows"], strict=True):
            if item["cal_graph_sha256"] != inputs[cell]["cal_graph_sha256"][source["c"]]:
                raise ValueError("旧校准图不符")
            theta, _ = source_table(ctx, cell, seed, source)
            historical(ctx, cell, seed, item, theta)
    finish(path, dict(spec=PLAN, phase=args.phase, commit=commit, teachers=refs,
                      inputs=inputs, seconds=perf_counter()-begin))
    return check_preflight(args.out, args.phase, commit)
