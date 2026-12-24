"""04e 并发预检。每个进程单卡，只用合成输入，重建随机权重。"""
import json
import multiprocessing as mp
import os
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader as IndexLoader
from torch_geometric.loader import DataLoader

from batch_packed import Packed, materialize, synthetic
import direct_guard as guard
from gnn2snn.config import Config
from gnn2snn.direct_train.network import Direct
from gnn2snn.teachers import Teacher
from gnn2snn.teachers.engine import epoch_pass, optimization
from gnn2snn.teachers.state import revision, seed_all

WARM, BATCHES = 20, 96


def batches(ds, size, count, packed):
    opts = dict(batch_size=size, shuffle=True, pin_memory=True,
                generator=torch.Generator().manual_seed(109))
    if packed:
        items = Packed.from_dataset(materialize(ds))
        loader = IndexLoader(range(len(items)), collate_fn=items, **opts)
    else:
        loader = DataLoader(ds, **opts)
    if len(loader) != count:
        raise ValueError("批数不符")
    return loader


def worker(i, barrier, queue, start):
    os.sched_setaffinity(0, set(range(start + i*5, start + i*5 + 5)))
    torch.set_num_threads(1)
    guard.thread_counts()
    device = torch.device("cuda")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA RTX 6000D":
        raise RuntimeError("设备不符")
    for name in ("gin_plus", "gin"):
        cfg = Config.load(Path("configs/cifar10-sp") / (name + ".json"))
        size = cfg.batch_size
        datasets = [synthetic(size * n, 331 + i) for n in (WARM, BATCHES)]
        for packed in (False, True):
            for spiking in (True, False):
                seed_all(400 + i)
                net = (Direct(cfg, steps=8) if spiking else Teacher(cfg)).to(device)
                opt, _ = optimization(net, cfg)
                warm, measured = [batches(ds, size, n, packed)
                                  for ds, n in zip(datasets, (WARM, BATCHES), strict=True)]
                epoch_pass(net, warm, cfg, device, opt)
                torch.cuda.synchronize()
                guard.check_card()
                torch.cuda.reset_peak_memory_stats()
                barrier.wait()
                tic = time.monotonic()
                epoch_pass(net, measured, cfg, device, opt)
                torch.cuda.synchronize()
                toc = time.monotonic()
                peak = torch.cuda.max_memory_allocated()
                barrier.wait()
                queue.put((name, spiking, packed, tic, toc, peak, i))
                del net, opt, warm, measured
                torch.cuda.empty_cache()
                barrier.wait()


def main():
    guard.check_sources()
    card = guard.check_card()
    if card["other_processes"]:
        raise RuntimeError("预检需要一张空卡")
    ctx = mp.get_context("spawn")
    for count in (1, 2, 4, 8):
        barrier, q = ctx.Barrier(count, timeout=180), ctx.Queue()
        procs = [ctx.Process(target=worker, args=(i, barrier, q, card["card"]*56 + 4))
                 for i in range(count)]
        for p in procs:
            p.start()
        for _ in range(8):
            samples = [q.get(timeout=240) for _ in procs]
            if (len({s[:3] for s in samples}) != 1
                    or set(s[6] for s in samples) != set(range(count))):
                raise RuntimeError("预检进程未同步")
            name, spike, packed = samples[0][:3]
            seconds = max(s[4] for s in samples) - min(s[3] for s in samples)
            print(json.dumps(dict(commit=revision(), card=card["card"], workers=count,
                                  model=name, steps=8 if spike else 0, packed=packed,
                                  warm=WARM, batches=BATCHES, seconds=seconds,
                                  sum_peak=sum(s[5] for s in samples),
                                  batches_per_sec=BATCHES*count/seconds)), flush=True)
        for p in procs:
            p.join()
            if p.exitcode != 0:
                raise RuntimeError("子进程退出异常")


if __name__ == "__main__":
    main()
