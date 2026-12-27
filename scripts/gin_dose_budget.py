"""04j · 只用合成图核验两种骨架，选择并发度。此阶段不加载任何真实数据。"""
import gc
import math
import os
import time

import numpy as np
import torch

import direct_guard as guard
from batch_packed import synthetic
from gin_dose import (BASES, FAMILIES, Dose, base_jobs, build, confirm_jobs, for_card,
                      screen_jobs)
from gin_dose_train import check_state, deterministic, predict
from gin_inputs import make_loader, packed
from gin_learn import optimizer
from gin_noise import require
from gnn2snn.teachers.engine import epoch_pass
from gnn2snn.teachers.state import seed_all

WORKERS = 8
CANDIDATES = {"a": (4, 8), "s": (1, 2, 4)}
SAMPLES, EVAL = 96, 32
RESERVE = 0.75
HOURS = 21.


def configure(card, lane):
    os.sched_setaffinity(0, set(range(56*card+5*lane+4, 56*card+5*lane+9)))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    guard.thread_counts()
    require(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA RTX 6000D"
            and os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1", "预检卡、线程或确定性环境不符")
    device = torch.device("cuda:0")
    torch.cuda.init()
    return device


def cases():
    return [(a, k, n) for a in FAMILIES for k in CANDIDATES for n in CANDIDATES[k]]


def one(arch, side, lane, train, val, device, barrier):
    job = Dose(arch, side, *(BASES[3] if side == "a" else (4, 0)), 30, 901)
    return time_model(job, build, lane, train, val, device, barrier)


def time_model(job, builder, lane, train, val, device, barrier):
    cfg = job.config()
    seed_all(41100+lane)
    model = builder(job, cfg).to(device)
    opt, _ = optimizer(model, cfg)
    stream = torch.Generator().manual_seed(808+lane)
    loader = make_loader(train, 128, stream)
    held = make_loader(val, 128)
    epoch_pass(model, held, cfg, device, opt)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    rng, gpu = torch.get_rng_state(), torch.cuda.get_rng_state(device)
    # 逐位核对两次独立前向，且开关复原、随机流、BN 和参数不变。
    sample = val(list(range(128))).to(device)
    with torch.no_grad():
        with deterministic(model, device):
            outputs = (model(sample), model(sample))
    require(torch.equal(*outputs) and torch.isfinite(outputs[0]).all().item(), "合成前向不确定")
    hits = predict(model, val, device)
    require(np.array_equal(hits, predict(model, val, device)) and model.training
            and torch.equal(rng, torch.get_rng_state()) and torch.equal(gpu, torch.cuda.get_rng_state())
            and not torch.are_deterministic_algorithms_enabled(), "确定性评估或状态恢复失败")
    check_state(model, state)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    barrier.wait()
    t0 = time.monotonic()
    epoch_pass(model, loader, cfg, device, opt)
    torch.cuda.synchronize()
    t1 = time.monotonic()
    barrier.wait()
    t2 = time.monotonic()
    with deterministic(model, device):
        epoch_pass(model, held, cfg, device)
    torch.cuda.synchronize()
    return (t0, t1, t2, time.monotonic(), torch.cuda.max_memory_allocated())


def worker(lane, card, barrier, timing_barriers, queue):
    device = configure(card, lane)
    train = packed(synthetic(128*SAMPLES, 42800+lane))
    val = packed(synthetic(128*EVAL, 42900+lane))
    for arch, side, concurrency in cases():
        barrier.wait()
        if lane < concurrency:
            require(guard.check_card()["card"] == card, "物理卡变化")
            result = one(arch, side, lane, train, val, device, timing_barriers[concurrency])
            queue.put((arch, side, concurrency, lane, result))
            gc.collect()
            torch.cuda.empty_cache()
        barrier.wait()


def profile(card):
    ctx = torch.multiprocessing.get_context("spawn")
    gates = {n: ctx.Barrier(n, timeout=300) for _, _, n in cases()}
    barrier, q = ctx.Barrier(WORKERS, timeout=300), ctx.Queue()
    processes = [ctx.Process(target=worker, args=(i, card, barrier, gates, q)) for i in range(WORKERS)]
    for p in processes:
        p.start()
    measurements = []
    try:
        results = [q.get(timeout=360) for _ in range(sum(c[2] for c in cases()))]
        for arch, side, n in cases():
            data = [(i, r) for a, k, m, i, r in results if (a, k, m) == (arch, side, n)]
            require(sorted(i for i, _ in data) == list(range(n)), "合成进程不齐")
            times = [r for _, r in data]
            elapsed = [max(t[k+1] for t in times)-min(t[k] for t in times) for k in (0, 2)]
            measurements.append(dict(arch=arch, side=side, lanes=n, card=card,
                                     train_seconds=elapsed[0], val_seconds=elapsed[1],
                                     peak=sum(t[4] for t in times)))
        for p in processes:
            p.join(timeout=120)
            require(p.exitcode == 0, "合成进程异常")
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join()
    return measurements


def per_epoch(observation):
    t, v, n = (observation[k] for k in ("train_seconds", "val_seconds", "lanes"))
    require(math.isfinite(t) and math.isfinite(v) and min(t, v) > 0
            and 0 < observation["peak"] < 64*2**30, "预检耗时或显存越界")
    return (313*t/SAMPLES + 40*v/EVAL)/n


def lane_bound(jobs, n):
    """与 jobs[lane::width] 对应，尾部不足 n 个进程仍按测得的满并发单道时间计。"""
    rounds = [224 if j.percent else 160 for j in jobs]
    width = min(n, len(jobs))
    return n*max((sum(rounds[i::width]) for i in range(width)), default=0)


def estimate(observations):
    """预估按同卡整组最坏份数，不计候选碰巧重合的折扣，零档、非零档分列。"""
    require(len(observations) == len(cases())*2 and all(
        sorted((r["arch"], r["side"], r["lanes"]) for r in observations if r["card"] == card)
        == sorted(cases()) for card in range(2)), "两张卡预检未齐")
    chosen = dict(gcn=list(BASES[0]), doses={a+"-"+s: 50 for a in FAMILIES for s in ("a", "s")},
                  include_temp=True)
    matrix = base_jobs()+screen_jobs(chosen["gcn"])+confirm_jobs(chosen)
    require(len(matrix) == 154, "最大矩阵不符")
    configs = {}
    for card in (0, 1):
        per_card = {}
        for arch in FAMILIES:
            for kind in ("a", "s"):
                key = arch+"-"+kind
                jobs = [j for j in for_card(matrix, card) if j.family == arch and
                        bool(j.steps) == (kind == "s")]
                totals = {}
                for r in observations:
                    if (r["card"], r["arch"], r["side"]) != (card, arch, kind):
                        continue
                    n = r["lanes"]
                    # 每个阶段分开启动，考虑不足一整批并发的尾部。
                    times = {}
                    for stage in ("base", "screen", "confirm"):
                        tasks = [j for j in jobs if j.stage == stage]
                        times[stage] = per_epoch(r)*lane_bound(tasks, n)/3600
                    tasks = [j for j in jobs if j.stage == "confirm" and j.kind != "temp"]
                    temp = times["confirm"] - per_epoch(r)*lane_bound(tasks, n)/3600
                    totals[n] = dict(hours=sum(times.values()), temp=temp, stages=times)
                best = min(totals, key=lambda n: (totals[n]["hours"], n))
                per_card[key] = dict(lanes=best, **totals[best])
        configs[str(card)] = per_card
    wall = [sum(x["hours"] for x in c.values())+RESERVE for c in configs.values()]
    reduced = [sum(x["hours"]-x["temp"] for x in c.values())+RESERVE for c in configs.values()]
    # 两卡在每个阶段结束时会合。每次取该阶段较慢的一张卡，再相加。
    def elapsed(skip_temp):
        def duration(card, stage):
            return sum(t["stages"][stage] - (t["temp"] if stage == "confirm" and skip_temp else 0)
                       for t in card.values())
        return RESERVE+sum(max(duration(c, k) for c in configs.values())
                           for k in ("base", "screen", "confirm"))
    full_wall, reduced_wall = elapsed(False), elapsed(True)
    include = full_wall <= HOURS
    return dict(cards=configs, full=wall, reduced=reduced, reserve=RESERVE,
                full_wall=full_wall, reduced_wall=reduced_wall,
                include_temp=include, feasible=include or reduced_wall <= HOURS,
                limit=HOURS, train_batches=SAMPLES, val_batches=EVAL)
