"""独占单卡，计时只用训练集，首轮预热。"""

import argparse
import gc
import json
import os
from pathlib import Path
from statistics import mean

import torch
from teachers import gpu_pids
from torch_geometric.loader import DataLoader

from gnn2snn.direct_train import TimingPrototype
from gnn2snn.graphs import load_split
from gnn2snn.stage0 import D15_VARIANT, ROOT, d15_configurations, require_clean
from gnn2snn.teachers import Teacher
from gnn2snn.teachers.engine import epoch_pass, optimization
from gnn2snn.teachers.state import seed_all
from gnn2snn.teachers.train import identity


def direct_case(cfg):
    return (cfg.dataset in ("mnist-sp", "cifar10-sp") and cfg.model != "mlp"
            and (not cfg.plus or cfg.dataset == "cifar10-sp"))


def exclusive():
    if gpu_pids(os.environ["CUDA_VISIBLE_DEVICES"]) - {os.getpid()}:
        raise RuntimeError("卡上有其他计算进程，停止计时")


def measure(cfg, train, direct, device):
    seed = cfg.seeds[0]
    seed_all(seed)
    loader = DataLoader(train, batch_size=cfg.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed), pin_memory=True)
    model = Teacher(cfg)
    if direct == "joint":
        from gnn2snn.direct_train.network import Direct
        seed_all(seed)
        model = Direct(cfg)
    elif direct:
        model = TimingPrototype(model)
    model.to(device)
    opt, scheduler = optimization(model, cfg)
    times = []
    for i in range(3 if direct else 4):
        exclusive()
        if i == 1:
            torch.cuda.reset_peak_memory_stats()
        times.append(epoch_pass(model, loader, cfg, device, opt)["seconds"])
        if cfg.plus:
            scheduler.step()
        exclusive()
    return dict(seconds=times, mean_seconds=mean(times[1:]),
                peak_allocated_bytes=torch.cuda.max_memory_allocated())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--d15", action="store_true", required=True, help="只重测 GIN+")
    args = parser.parse_args()
    require_clean()
    dest = ROOT / "d15" / "timing.json"
    if dest.exists():
        raise FileExistsError(dest)
    exclusive()
    device = torch.device("cuda")
    rows = []
    for path, cfg in d15_configurations():
        train = load_split(args.data, cfg.dataset, "train")
        row = identity(path, cfg, cfg.seeds[0], device, True)
        row.update(mode="timing", variant=D15_VARIANT, teacher=measure(cfg, train, False, device))
        if direct_case(cfg):
            gc.collect()
            direct = measure(cfg, train, True, device)
            row.update(direct_t4=direct, ratio=direct["mean_seconds"] / row["teacher"]["mean_seconds"])
        rows.append(row)
        print(path, row["teacher"], flush=True)
        del train
        gc.collect()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(rows, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
