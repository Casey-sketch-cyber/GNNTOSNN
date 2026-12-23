"""04c。只构造合成图，不加载图文件、教师、断点或训练成绩。"""
import argparse
import json
import math
import os
import re
from itertools import permutations
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from batch_packed import BATCH, MODES, Packed, loader, materialize, synthetic, tensor_bytes
from batch_parity import check_epochs, check_updates
from gnn2snn.stage0 import require_clean
from gnn2snn.teachers.state import revision, versions

PLAN = "3a8119929dff532da7032c20740e7c8f68ef9c23"
SEED = 7
N = 4093
SIZES = (4096, N)


def one(ds, seed):
    source = loader(ds, torch.Generator().manual_seed(seed))
    graphs = batches = 0
    tic = perf_counter()
    for batch in source:
        batches += 1
        graphs += batch.num_graphs
    seconds = perf_counter()-tic
    if graphs != len(ds) or batches != math.ceil(len(ds)/BATCH) or not seconds > 0:
        raise ValueError("供图不完整")
    return seconds


def stages(ds, seed):
    """各方法单独按同一索引序列记录 Python 取图与拼批。分段时间不替代完整遍历。"""
    gen = torch.Generator().manual_seed(seed)
    source = loader(ds, gen)
    # 使用框架产生的批次索引，不自行复制随机数消耗。各组采用同一初态。
    get_seconds = collate_seconds = 0.
    seen = 0
    for ids in source.batch_sampler:
        start = perf_counter()
        samples = [source.dataset[i] for i in ids]
        end = perf_counter()
        batch = source.collate_fn(samples)
        stamp = perf_counter()
        get_seconds += end-start
        collate_seconds += stamp-end
        seen += batch.num_graphs
    if seen != len(ds):
        raise ValueError("取图数量不符")
    return dict(fetch=get_seconds, collate=collate_seconds)


def summarize(times, count):
    data = {}
    for k in MODES:
        elapsed = [v["seconds"][k] for v in times]
        if not all(0 < t < math.inf for t in elapsed):
            raise ValueError("计时不符")
        med = median(elapsed)
        data[k] = dict(median=med, minimum=min(elapsed), maximum=max(elapsed),
                       ms_per_batch=1000*med/math.ceil(count/BATCH), graphs_per_second=count/med,
                       ratio=data["original"]["median"]/med if data else 1.)
    return data


def bench(count=N, seed=SEED):
    start = perf_counter()
    raw = synthetic(count, seed)
    built = perf_counter()
    prepared = materialize(raw)
    stamp = perf_counter()
    packed = Packed.from_dataset(prepared)
    done = perf_counter()
    ds = dict(zip(MODES, (raw, prepared, packed), strict=True))
    assembly = dict(synthetic=built-start, features=stamp-built, packed_extra=done-stamp)
    # 整块路径复用预先拼好的特征。
    sizes = packed.nodes.diff()
    shape = dict(graphs=len(raw), nodes=len(packed.x), edges=packed.edge.size(1),
                 min_nodes=int(sizes.min()), max_nodes=int(sizes.max()), batches=math.ceil(count/BATCH),
                 tail=count % BATCH or BATCH)
    warmup = {k: one(v, seed) for k, v in ds.items()}
    times = []
    for i, order in enumerate(permutations(MODES)):
        s = seed+i+1
        seconds = {k: one(ds[k], s) for k in order}
        times.append(dict(order=list(order), seed=s, seconds=seconds))
    stages_by_mode = {k: stages(ds[k], seed) for k in ds}
    return dict(shape=shape, assembly_seconds=assembly, bytes={k: tensor_bytes(v) for k, v in ds.items()},
                warmup=warmup, repeat=times, stats=summarize(times, count),
                breakdown_seconds=stages_by_mode, pin_seconds=None, transfer_seconds=None,
                gpu_seconds=None, missing="纯 CPU 合成供图测量，不锁页、不传输、不计 GPU 训练")


def check(r):
    meta = r["runtime"]
    if (r["plan"] != PLAN or meta["threads"] != 1 or meta["omp"] != "1" or meta["mkl"] != "1"
            or meta["cuda_visible"] != "" or r["seed"] != SEED or r["batch_size"] != BATCH
            or r["workers"] != 0 or not re.fullmatch("[0-9a-f]{40}", meta["commit"])
            or not meta["versions"] or not meta["cpu"]):
        raise ValueError("实验范围错误")
    if tuple(item["graphs"] for item in r["equivalence"]) != SIZES:
        raise ValueError("合成样本范围错误")
    for item in r["equivalence"]:
        n, rows = item["graphs"], item["epochs"]
        if not item["equal"] or len(rows) != 4 or len({v["order"] for v in rows}) != 4:
            raise ValueError("缺少跨轮比较")
        for key in ("sampler", "global_train", "global_val", "order"):
            if (any(not re.fullmatch("[0-9a-f]{64}", v[key]) for v in rows)
                    or len({v[key] for v in rows}) != 4):
                raise ValueError("遗漏随机状态或图序摘要")
        for i, v in enumerate(rows, 1):
            if (v["epoch"] != i or v["restored"] != (i >= 3) or v["runs"] != 2+int(i >= 3)
                    or v["val_batches"] != 3 or v["train_batches"] != math.ceil(n/BATCH)
                    or v["tail"] != (n % BATCH or BATCH) or v["global_train"] == v["global_val"]
                    or v["batch_checks"] != (v["train_batches"]+3)*v["runs"]
                    or (i > 1 and rows[i-2]["global_val"] != v["global_train"])):
                raise ValueError("尾批、恢复或随机状态错误")
    rows = r["updates"]
    if ([(v["model"], v["dropout"]) for v in rows] !=
            [(m, d) for m in ("gcn_plus", "gin_plus") for d in (0., .05)]
            or not all(v["equal"] and v["maximum_absolute_error"] == 0. and v["gradients"] == 66
                       and v["batches"] == 3 and v["updates"] == 6 and v["steps"] == 4
                       and v["seed"] == SEED for v in rows)):
        raise ValueError("模型或更新不一致")
    b = r["probe"]
    for name in ("bytes", "warmup", "breakdown_seconds"):
        if set(b[name]) != set(MODES):
            raise ValueError("缺少比较组")
    for name in MODES:
        pieces = b["breakdown_seconds"][name]
        if (not b["bytes"][name] > 0 or not b["warmup"][name] > 0
                or set(pieces) != {"fetch", "collate"} or min(pieces.values()) <= 0):
            raise ValueError("分项时间或存储不符")
    prep = b["assembly_seconds"]
    shape = b["shape"]
    if (set(prep) != {"synthetic", "features", "packed_extra"} or min(prep.values()) <= 0
            or any(set(v["seconds"]) != set(MODES) for v in b["repeat"])
            or not 86 <= shape["min_nodes"] < shape["max_nodes"] <= 150
            or not 86*N < shape["nodes"] < 150*N
            or not 87*8 <= shape["nodes"]*8 - shape["edges"] <= 151*8
            or not b["missing"]
            or b["shape"]["graphs"] != N or b["shape"]["tail"] != N % BATCH
            or b["shape"]["batches"] != math.ceil(N/BATCH)
            or [tuple(v["order"]) for v in b["repeat"]] != list(permutations(MODES))
            or [v["seed"] for v in b["repeat"]] != list(range(SEED+1, SEED+7))
            or b["stats"] != summarize(b["repeat"], N)
            or any(b[k] is not None for k in ("pin_seconds", "transfer_seconds", "gpu_seconds"))):
        raise ValueError("计时数据不完整")
    json.dumps(r, allow_nan=False)


def measure():
    require_clean()
    if (torch.cuda.is_available() or os.getenv("CUDA_VISIBLE_DEVICES") != ""
            or os.getenv("OMP_NUM_THREADS") != "1" or os.getenv("MKL_NUM_THREADS") != "1"):
        raise RuntimeError("隐藏 GPU 且 OMP 和 MKL 限一线程")
    torch.set_num_threads(1)
    model = next(line.partition(":")[2].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
                 if line.startswith("model name"))
    runtime = dict(cpu=model, threads=torch.get_num_threads(), omp=os.getenv("OMP_NUM_THREADS"),
                   mkl=os.getenv("MKL_NUM_THREADS"), cuda_visible=os.getenv("CUDA_VISIBLE_DEVICES"),
                   commit=revision(), versions=versions())
    stream = [check_epochs(n, SEED) for n in SIZES]
    updates = [check_updates(a, drop, SEED) for a in ("gcn_plus", "gin_plus") for drop in (False, True)]
    return dict(plan=PLAN, runtime=runtime, seed=SEED, batch_size=BATCH, workers=0,
                equivalence=stream, updates=updates, probe=bench())


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    cli.add_argument("--check", action="store_true", help="只核对已归档的合成结果")
    args = cli.parse_args()
    if args.check:
        record = json.loads(args.output.read_bytes())
        check(record)
    else:
        if args.output.exists():
            raise FileExistsError(args.output)
        record = measure()
        check(record)
        with args.output.open("x", encoding="utf8", newline="\n") as f:
            json.dump(record, f, indent=2, ensure_ascii=False, allow_nan=False)
            f.write("\n")
    print(json.dumps(record["probe"]["stats"], allow_nan=False))
