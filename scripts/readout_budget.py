"""04o 双卡四路合成预检。先决定确认编号数，不根据筛选结果再算。"""
import gc
import math
import time

import torch

import direct_guard as guard
from batch_packed import synthetic
from gin_dose_budget import EVAL, SAMPLES, configure
from gin_inputs import packed
from gin_noise import require
from if_scale_budget import side, time_model
from readout_model import MAIN, SEARCH, TAGS, build, profiles, screen, waves

LANES, EPOCHS, LIMIT = 4, 240, 18.5
MEMORY = 64*2**30


def estimate(measurements):
    require(len(measurements) == 2, "两张卡都需要预检")
    seconds, peak = {}, {}
    for card in (0, 1):
        groups = measurements[card]["measured"]
        require(len(groups) == len(TAGS), "预检组数变化")
        for runs, rec in zip(profiles(card), groups, strict=True):
            tag = runs[0].tag
            u, v, mem = rec["train_seconds"], rec["val_seconds"], rec["peak"]
            require(rec["card"] == card and rec["lanes"] == len(runs) == LANES
                    and rec["keys"] == [j.key for j in runs] and rec["side"] == side(runs[0])
                    and min(u, v, mem) > 0 and all(math.isfinite(x) for x in (u, v, mem)),
                    "预检身份或测量错误")
            seconds[tag] = max(seconds.get(tag, 0.), 235*u/SAMPLES + 40*v/EVAL)
            peak[tag] = max(peak.get(tag, 0), mem)
    screening = sum(max(seconds[j.tag] for j in wave) for wave in waves(screen(), 0))
    confirmation = sum(seconds[k] for k in TAGS+SEARCH)
    extension = sum(seconds[k[:2]] for k in MAIN)
    base = 1.5+(screening+confirmation)*EPOCHS/3600
    full = base+extension*EPOCHS/3600
    feasible = base <= LIMIT and max(peak.values()) < MEMORY
    extra = feasible and full <= LIMIT
    return dict(seconds=seconds, peak=peak, base_hours=base, full_hours=full,
                feasible=feasible, extra=extra, hours=full if extra else base, max_hours=LIMIT,
                epochs=EPOCHS, margin=1.5, train_batches=SAMPLES, val_batches=EVAL)


def worker(lane, card, gate, queue):
    device = configure(card, lane)
    train = packed(synthetic(128*SAMPLES, 47080+lane))
    val = packed(synthetic(128*EVAL, 47090+lane))
    for wave, group in enumerate(profiles(card)):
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
    group = profiles(card)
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
