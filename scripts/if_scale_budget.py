"""04n 每组双卡合成计时。四路一起测，预算只在正式训练之前使用。"""
import gc
import math
import time

import numpy as np
import torch

import direct_guard as guard
from batch_packed import synthetic
from gin_dose_budget import EVAL, SAMPLES, configure
from gin_dose_train import check_state, deterministic, predict
from gin_inputs import make_loader, packed
from gin_noise import require
from gnn2snn.teachers.engine import epoch_pass
from gnn2snn.teachers.state import seed_all
from if_scale_model import TAGS, build, optimizer, waves

LANES, EPOCHS, LIMIT = 4, 240, 20.5
MEMORY = 64*2**30


def side(job):
    return "s" if job.steps else "a"


def estimate(profiles):
    require(len(profiles) == 2, "两张卡都需要预检")
    seconds, peak = {}, {}
    for card in (0, 1):
        groups = profiles[card]["measured"]
        require(len(groups) == len(TAGS), "预检组数变化")
        for runs, rec in zip(waves(card, True), groups, strict=True):
            tag = runs[0].tag
            u, v, mem = rec["train_seconds"], rec["val_seconds"], rec["peak"]
            require(rec["card"] == card and rec["lanes"] == len(runs) == LANES
                    and rec["keys"] == [j.key for j in runs] and rec["side"] == side(runs[0])
                    and min(u, v, mem) > 0 and all(math.isfinite(x) for x in (u, v, mem)),
                    "预检身份或测量错误")
            seconds[tag] = max(seconds.get(tag, 0.), 274*u/SAMPLES + 40*v/EVAL)
            peak[tag] = max(peak.get(tag, 0), mem)
    base = 1.+sum(seconds[k] for k in TAGS[:-1])*EPOCHS/3600
    full = base+seconds["gcn-G"]*EPOCHS/3600
    feasible = base <= LIMIT and all(peak[k] < MEMORY for k in TAGS[:-1])
    extra = feasible and full <= LIMIT and peak["gcn-G"] < MEMORY
    return dict(seconds=seconds, peak=peak, base_hours=base, full_hours=full,
                feasible=feasible, with_g=extra, hours=full if extra else base, max_hours=LIMIT,
                epochs=EPOCHS, margin=1., train_batches=SAMPLES, val_batches=EVAL)


# 与 04j time_model 相同，只接入本轮真实的读出衰减分组。
def time_model(job, builder, lane, train, val, device, barrier):
    cfg = job.config()
    seed_all(41100+lane)
    model = builder(job, cfg).to(device)
    opt, _ = optimizer(model, cfg, job)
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


def worker(lane, card, gate, queue):
    device = configure(card, lane)
    train = packed(synthetic(128*SAMPLES, 46080+lane))
    val = packed(synthetic(128*EVAL, 46090+lane))
    for wave, group in enumerate(waves(card, True)):
        job = group[lane]
        gate.wait()
        require(guard.check_card()["card"] == card, "预检物理卡变化")
        times = time_model(job, build, lane, train, val, device, gate)
        queue.put((wave, lane, job.key, times))
        gc.collect()
        torch.cuda.empty_cache()
        gate.wait()


def profile(card):
    ctx = torch.multiprocessing.get_context("spawn")
    gate, queue = ctx.Barrier(LANES, timeout=300), ctx.Queue()
    group = waves(card, True)
    pending = [ctx.Process(target=worker, args=(i, card, gate, queue)) for i in range(LANES)]
    try:
        start = time.time_ns()
        for proc in pending:
            proc.start()
        rows = [queue.get(timeout=360) for _ in range(sum(map(len, group)))]
        out = []
        for wave, jobs in enumerate(group):
            seen = sorted((i, k, v) for w, i, k, v in rows if wave == w)
            require([(i, k) for i, k, _ in seen] == list(enumerate(j.key for j in jobs)),
                    "预检进程或配方不齐")
            stamps = [v for _, _, v in seen]
            t, v = [max(m[j+1] for m in stamps)-min(m[j] for m in stamps) for j in (0, 2)]
            out.append(dict(card=card, side=side(jobs[0]), keys=[j.key for j in jobs], lanes=LANES,
                            train_seconds=t, val_seconds=v, peak=sum(m[4] for m in stamps)))
        for proc in pending:
            proc.join(timeout=120)
            require(proc.exitcode == 0, "合成预检异常")
        return dict(start_ns=start, end_ns=time.time_ns(), measured=out)
    finally:
        for proc in pending:
            if proc.pid is not None and proc.is_alive():
                proc.terminate()
                proc.join()
