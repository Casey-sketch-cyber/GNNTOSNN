"""八个单卡进程与四个 CPU 进程的并发合成演练。真实数据目录不在参数中。"""
import os
import resource
import subprocess
import sys
import time
from pathlib import Path

from .base import code_version, load_json, need, record, stamp
from .schedule import check_gpu
from .spec import EPOCHS, PATIENCE


def cpu(dest, lane):
    from .classic import matrices, fit_classic
    from .synthetic import synthetic

    out = dest/f"cpu{lane}"
    out.mkdir()
    log = {}
    for key, n, size in (("r5", 4000, 509), ("rb", 1600, 430), ("n1", 3288, 30)):
        a = synthetic(key, n, size, 5304+lane*2, key != "n1")
        v = synthetic(key, n//8, size, 5305+lane*2, key != "n1")
        for pack in (a, v):
            for value in pack.values():
                value.setflags(write=False)
        times = {}
        tic = time.monotonic()
        for name, xt, xv in matrices(dest/"kernel05b.so", a, v, True):
            built = time.monotonic()-tic
            trials = []
            for cfg in range(4):
                run = fit_classic(name, xt, a["y"], xv, v["y"], cfg, out/f"{key}-{name}-{cfg}.bin")
                trials.append(run["seconds"])
            times[name] = {"feature_seconds": built, "seconds": trials}
            tic = time.monotonic()
        log[key] = times
    record(dest/f"c{lane}.json", {"lane": lane, "timing": log,
                                 "peak_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})


def pressure(dest, result):
    from .features import kernel_library

    head = code_version()
    started = stamp()
    gpus = check_gpu()
    dest.mkdir()
    kernel_library(dest)
    jobs = []
    begin = time.monotonic()
    for lane in range(4):
        for label in ("0", "1", ""):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=label)
            job = ["countgin.pressure", str(dest), "cpu", str(lane)]
            if label:
                path = dest/f"g{label}-{lane}.json"
                job = ["countgin.timing", str(path), str(lane)]
            jobs.append(subprocess.Popen([sys.executable, "-B", "-m", *job], env=env))
    codes = [p.wait() for p in jobs]
    need(codes == [0]*12, "合成压力测试未全通过")
    elapsed = time.monotonic()-begin
    cpu_reports = [load_json(dest/f"c{i}.json") for i in range(4)]
    cuda = [load_json(dest/f"g{gpu}-{i}.json") for gpu in range(2) for i in range(4)]
    estimate = {k: max(t["stats"][k]["seconds"] for t in cuda)/3 * EPOCHS * 70/8/3600
                for k in ("r5", "rb", "n1")}
    print(record(result, {"version": head, "start": started, "finish": stamp(),
                          "gpus": gpus, "epoch_cap": EPOCHS, "patience": PATIENCE,
                          "elapsed": elapsed, "gpu_hours_elapsed_projection": estimate,
                          "projected_wall_hours": sum(estimate.values()), "cuda": cuda,
                          "cpu": cpu_reports, "all_synthetic": True}))


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[2] == "cpu":
        cpu(Path(sys.argv[1]), int(sys.argv[3]))
    else:
        pressure(Path(sys.argv[1]), Path(sys.argv[2]))
