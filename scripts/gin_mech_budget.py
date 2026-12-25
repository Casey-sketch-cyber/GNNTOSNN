"""04f 的合成计时和只依赖耗时的二级矩阵开关。"""
import json
import math
import multiprocessing as mp
import os
import time

import torch

import direct_guard as guard
from batch_packed import synthetic
from gin_concurrency import BATCHES, WARM, batches
from gin_learn import optimizer
from gin_mechanism import CROSS, DOSES, Case, build, cases
from gin_study import RESULTS
from gnn2snn.teachers.engine import epoch_pass
from gnn2snn.teachers.state import seed_all, sha256

PRIOR = RESULTS / "concurrency.jsonl"
WORKERS = 8


def estimate(times):
    speeds = {}
    for line in PRIOR.read_bytes().splitlines():
        s = json.loads(line)
        if s["packed"]:
            key = s["model"], s["steps"]
            speeds[key] = max(speeds.get(key, 0.), s["batches_per_sec"])
    if set(times) != set(CROSS) or not all(math.isfinite(t) and t > 0 for t in times.values()):
        raise ValueError("两项合成计时必须为有限正数")
    groups = dict(core=0., doses=0., cross=0.)
    for case in cases():
        if case.old:
            continue
        if case.variant in CROSS:
            speed = WORKERS * BATCHES / times[case.variant]
            group = "cross"
        else:
            speed = speeds[case.config().model, case.steps]
            group = "doses" if case.variant in DOSES else "core"
        groups[group] += (200 * 3126 if case.config().plus else 160 * 392) / speed / 3600
    hours = sum(groups.values()) + 2.
    excluded = []
    for group, variants in (("cross", CROSS), ("doses", DOSES)):
        if hours > 44.:
            excluded.extend(variants)
            hours -= groups[group]
    if hours > 44.:
        raise ValueError("核心任务超过预计资源，保留矩阵待复核")
    return dict(prior=sha256(PRIOR), seconds=times, workers=WORKERS, batches=BATCHES,
                warm=WARM, hours=groups, probes=2., total=hours, excluded=excluded)


def worker(lane, start, barrier, queue):
    os.sched_setaffinity(0, set(range(start+5*lane, start+5*lane+5)))
    torch.set_num_threads(1)
    guard.thread_counts()
    device = torch.device("cuda")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA RTX 6000D":
        raise ValueError("需要独占可见的一张 RTX 6000D")
    for variant in CROSS:
        job = Case("gin", variant, 801)
        cfg = job.config()
        seed_all(748+lane)
        net = build(job, cfg).to(device)
        opt, scheduler = optimizer(net, cfg)
        warm, measured = (batches(synthetic(n*16, 840+lane), 16, n, True) for n in (WARM, BATCHES))
        epoch_pass(net, warm, cfg, device, opt)
        scheduler.step()
        torch.cuda.synchronize()
        guard.check_card()
        barrier.wait()
        tic = time.monotonic()
        epoch_pass(net, measured, cfg, device, opt)
        torch.cuda.synchronize()
        queue.put((variant, lane, tic, time.monotonic()))
        barrier.wait()
        del net, opt, scheduler
        torch.cuda.empty_cache()


def timing():
    info = guard.check_card()
    if guard.gpu_pids(os.environ["CUDA_VISIBLE_DEVICES"]) - {os.getpid()}:
        raise ValueError("合成预检需要一张空卡")
    ctx = mp.get_context("spawn")
    q, barrier = ctx.Queue(), ctx.Barrier(WORKERS, timeout=240)
    procs = [ctx.Process(target=worker, args=(i, info["card"]*56+4, barrier, q))
             for i in range(WORKERS)]
    for proc in procs:
        proc.start()
    times = {}
    for variant in CROSS:
        runs = [q.get(timeout=300) for _ in range(WORKERS)]
        if {(r[0], r[1]) for r in runs} != {(variant, i) for i in range(WORKERS)}:
            raise ValueError("合成计时分组不完整")
        times[variant] = max(r[3] for r in runs) - min(r[2] for r in runs)
    for proc in procs:
        proc.join()
        if proc.exitcode != 0:
            raise RuntimeError("合成预检中断")
    return estimate(times)
