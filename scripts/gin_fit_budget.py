"""04k 训练前预算。合成预检只测试将要使用的并发组合，不能删组。"""
from datetime import datetime, timezone
import gc
import math

import torch

import direct_guard as guard
from batch_packed import synthetic
from gin_dose import for_card
from gin_dose_budget import EVAL, SAMPLES, WORKERS, configure, time_model
from gin_fit import build, jobs
from gin_inputs import packed
from gin_noise import require

WIDTH = {"a": 8, "s": 4}
EPOCHS, MARGIN, REPORT_HOURS = 224, .75, 2.
DEADLINE = int(datetime(2026, 12, 27, 9, 36, 25, tzinfo=timezone.utc).timestamp())


def plans(card):
    ours = for_card(jobs(), card)
    for side, n in WIDTH.items():
        part = [j for j in ours if bool(j.steps) == (side == "s")]
        require(len(part) == 2*n, "每卡各类必须恰好两轮")
        yield side, part[:n]
        yield side, part[n:]


def worker(lane, card, barrier, clocks, queue):
    device = configure(card, lane)
    train = packed(synthetic(128*SAMPLES, 43800+lane))
    val = packed(synthetic(128*EVAL, 43900+lane))
    for i, (_, group) in enumerate(plans(card)):
        barrier.wait()
        if lane < len(group):
            require(guard.check_card()["card"] == card, "预检卡号变化")
            stamps = time_model(group[lane], build, lane, train, val, device, clocks[i])
            queue.put((i, lane, group[lane].key, stamps))
            gc.collect()
            torch.cuda.empty_cache()
        barrier.wait()


def profile(card):
    groups = list(plans(card))
    ctx = torch.multiprocessing.get_context("spawn")
    clocks = [ctx.Barrier(len(group), timeout=300) for _, group in groups]
    barrier, q = ctx.Barrier(WORKERS, timeout=300), ctx.Queue()
    procs = [ctx.Process(target=worker, args=(i, card, barrier, clocks, q)) for i in range(WORKERS)]
    try:
        for proc in procs:
            proc.start()
        results = [q.get(timeout=360) for _ in range(sum(len(group) for _, group in groups))]
        measurements = []
        for i, (side, group) in enumerate(groups):
            rows = sorted((lane, k, r) for ordinal, lane, k, r in results if ordinal == i)
            require([(lane, key) for lane, key, _ in rows] == list(enumerate(j.key for j in group)),
                    "合成并发组不齐")
            entries = [v for _, _, v in rows]
            spent = [max(t[j+1] for t in entries)-min(t[j] for t in entries) for j in (0, 2)]
            measurements.append(dict(side=side, lanes=len(group), keys=[j.key for j in group],
                                     train_seconds=spent[0], val_seconds=spent[1],
                                     peak=sum(t[4] for t in entries)))
        for proc in procs:
            proc.join(timeout=120)
            require(proc.exitcode == 0, "预检进程异常")
        return measurements
    finally:
        for proc in procs:
            if proc.pid is not None and proc.is_alive():
                proc.terminate()
                proc.join()


def epoch_seconds(m):
    t, v = m["train_seconds"], m["val_seconds"]
    require(math.isfinite(t) and math.isfinite(v) and min(t, v) > 0
            and 0 < m["peak"] < 64*2**30, "合成时间或显存超界")
    return 313*t/SAMPLES + 40*v/EVAL


def previous(cards):
    """从已核对的 04j 两卡预检取同并发原始耗时，不按平均占用打折。"""
    out = {}
    for card in (0, 1):
        by_side = {}
        for side, n in WIDTH.items():
            m, = [m for m in cards[card] if (m["card"], m["arch"], m["side"], m["lanes"])
                  == (card, "gin", side, n)]
            by_side[side] = epoch_seconds(m)
        out[str(card)] = by_side
    return out


def estimate(old, observed=None):
    require(set(old) == {"0", "1"} and all(set(m) == set(WIDTH)
            and all(math.isfinite(v) and v > 0 for v in m.values()) for m in old.values()),
            "04j 并发计时不全")
    slow = {c: dict(m) for c, m in old.items()}
    if observed is not None:
        require(len(observed) == 2, "预检卡数不符")
        for card in (0, 1):
            timings = observed[card]
            require(len(timings) == 4, "预检轮数不符")
            for r, (side, batch) in zip(timings, plans(card), strict=True):
                require(r["keys"] == [j.key for j in batch] and r["side"] == side
                        and r["lanes"] == WIDTH[side], "预检矩阵变化")
                worst = slow[str(card)]
                worst[side] = max(worst[side], epoch_seconds(r))
    hours = {side: max(s[side] for s in slow.values())*2*EPOCHS/3600 for side in WIDTH}
    wall = sum(hours.values()) + MARGIN
    return dict(seconds=slow, hours=hours, wall=wall, reserve=MARGIN, report=REPORT_HOURS,
                deadline=DEADLINE, latest_start_ns=(DEADLINE-math.ceil(3600*(wall+REPORT_HOURS)))*10**9,
                epochs=EPOCHS, train_batches=SAMPLES, val_batches=EVAL)


def enough(budget, now_ns):
    return 0 < now_ns <= budget["latest_start_ns"]
