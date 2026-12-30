"""04m 预检。每卡四路，同一路按任务书顺序计时，使用与正式训练相同的构造器。"""
import gc
import time

import torch

import direct_guard as guard
from batch_packed import synthetic
from direct_export import read
from gcn_scale import build, waves
from gin_dose_budget import EVAL, SAMPLES, configure, time_model
from gin_fit_budget import epoch_seconds
from gin_inputs import packed
from gin_noise import require

LANES = 4
EPOCHS = 240
LIMIT = 8.
MARGIN = .75


def side(job):
    return "s" if job.steps else "a"


def previous(old):
    results = []
    for card in (0, 1):
        raw = read(old/f"profile{card}.json")["measured"]
        item = {}
        for kind in ("s", "a"):
            r, = [m for m in raw if (m["card"], m["arch"], m["side"], m["lanes"]) ==
                  (card, "gcn", kind, LANES)]
            item[kind] = epoch_seconds(r)
        results.append(item)
    return results


def estimate(prior, measured):
    require(len(prior) == len(measured) == 2, "预检卡不全")
    slow = {k: max(item[k] for item in prior) for k in ("s", "a")}
    for card in (0, 1):
        groups = waves(card)
        require(len(measured[card]) == len(groups) == 7, "少一组预检")
        for batch, item in zip(groups, measured[card], strict=True):
            kind = side(batch[0])
            require(item["card"] == card and item["lanes"] == len(batch) == LANES
                    and item["keys"] == [job.key for job in batch] and item["side"] == kind,
                    "预检与排程不符")
            slow[kind] = max(slow[kind], epoch_seconds(item))
    hours = {k: slow[k]*n*EPOCHS/3600 for k, n in (("s", 3), ("a", 4))}
    wall = sum(hours.values()) + MARGIN
    return dict(seconds=slow, hours=hours, wall=wall, feasible=wall <= LIMIT, epochs=EPOCHS,
                limit=LIMIT, reserve=MARGIN, train_batches=SAMPLES, val_batches=EVAL)


def worker(lane, card, gate, queue):
    device = configure(card, lane)
    train = packed(synthetic(128*SAMPLES, 44080+lane))
    val = packed(synthetic(128*EVAL, 44090+lane))
    for wave, group in enumerate(waves(card)):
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
    group = waves(card)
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
