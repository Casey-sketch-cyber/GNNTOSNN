"""仅用独立人造图估计同一训练器在服务器 CPU 上的用时，不启动正式训练。"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import os
import resource
import sys
import time

from .common import (NEURAL, allow_only, check, date, record, schedule)
from .recording import location, sources


def worker(args):
    out, j, raw, work = args
    allow_only(raw, work, [])
    from .probe import sample
    from .neural import Bank, conf
    from .train import fit_one
    conf("cpu")
    alg = NEURAL[j % len(NEURAL)]
    root = out/str(j)
    root.mkdir(mode=0o700)
    result = {}
    for b in (0, 8):
        n = 128 if b == 0 else 2048
        train = Bank(*sample(n, 9590+b, True), "cpu")
        valid = Bank(*sample(n//4, 9580+b, True), "cpu").fixed()
        batch, freq, _ = schedule(b)
        d = fit_one(alg, 4+(j % 2), 9510+j, train, train.fixed(), valid,
                    root/(str(b)+".pt"), (batch, freq, 2))
        check(d["ticks"] == 2 and d["updates"] == freq*2, "timing steps")
        result[str(b)] = {"seconds": d["seconds"], "updates": d["updates"]}
    return dict(worker=j, alg=alg, timing=result,
                rss_mib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024, 2))


def main():
    s, d, rev = location()
    name, jobs = sys.argv[1:]
    workers = int(jobs)
    check(name.isalnum() and workers in (6, 12) and os.nice(0) >= 10, "probe bounds")
    out = s/"probes"/name
    out.mkdir(mode=0o700)
    t0 = time.monotonic()
    start = date()
    with ProcessPoolExecutor(max_workers=workers, mp_context=get_context("spawn")) as pool:
        results = list(pool.map(worker, [(out, j, d, s/"run1") for j in range(workers)]))
    check([p["worker"] for p in results] == list(range(workers)), "worker IDs")
    # 1920 次小样本拟合和 312 次大样本拟合。含短程重载的单位时间估计偏保守。
    total = sum(x["seconds"]/x["updates"]*(320*24*48 if b == "0" else 52*64*80)
                for p in results for b, x in p["timing"].items())/(workers//6)
    receipt = dict(code=rev, start=start, end=date(), success=True, mode="cpu_budget",
                   formal_data=False, sources=sources(), workers=workers, results=results,
                   busy_seconds=round(time.monotonic()-t0, 2), max_serial_hours=round(total/3600, 2))
    print(record(out/"receipt.json", receipt), receipt["max_serial_hours"], flush=True)


if __name__ == "__main__":
    main()
