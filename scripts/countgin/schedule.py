"""服务器父进程按候选族分配固定任务，每个子进程仅读本折，日志不显示分数。"""
import os
import subprocess
import sys
import time
from collections import deque

from .base import DATA, FOLDS, need

GROUPS = {
    "sum": ("gin", "ginr", "gind", "gindr", "linear", "gcn"),
    "mean": ("mean", "meanr", "meand", "meandr", "sage", "deepsets"),
    "mix": ("pna", "broadcast", "switch"),
}
GPU_LANES = 4
CPU_LANES = 4


def placement(fold, family):
    return None if family == "cpu" else fold % 2


def assignment(stage):
    jobs = {}
    for key in ("r5", "rb", "n1"):
        for fold in FOLDS:
            for family in (("cpu", *GROUPS) if stage == "fit" else ("cpu", "net")):
                jobs[f"{key}-{fold}-{family}"] = (key, fold, family, placement(fold, family))
    need({x[0] for x in jobs.values()} == set(DATA), "任务清单")
    return jobs


def schedule(stage, run, module, folder, jobs):
    """失败停止新增；已开始的独立任务在其下一安全边界停止。"""
    waiting = {i: deque(k for k, j in jobs.items() if j[3] == i) for i in (None, 0, 1)}
    limit = {None: CPU_LANES, 0: GPU_LANES, 1: GPU_LANES}
    active, finished, failed = {}, set(), []
    while active or any(waiting.values()):
        for unit, (proc, dev) in list(active.items()):
            result = proc.poll()
            if result is None:
                continue
            del active[unit]
            if result:
                failed.append(unit)
                (folder/"STOP").touch(exist_ok=True)
            else:
                finished.add(unit)
            print(stage, unit, result, len(finished), "/", len(jobs), flush=True)
        if (folder/"STOP").exists() or failed:
            if not active:
                break
        else:
            for dev, items in waiting.items():
                busy = sum(d == dev for _, d in active.values())
                for _ in range(min(limit[dev]-busy, len(items))):
                    unit = items.popleft()
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES="" if dev is None else str(dev))
                    with (folder/(unit+".log")).open("xb") as out:
                        cmd = [sys.executable, "-B", "-m", module, str(run), unit]
                        proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                                env=env, stdin=subprocess.DEVNULL)
                    active[unit] = (proc, dev)
        if active:
            time.sleep(1.)
    need(set(jobs) == finished and not failed and not (folder/"STOP").exists(),
         "任务失败，保留现场 "+str(failed))


def check_gpu():
    def query(kind, fields):
        return subprocess.check_output(
            ["nvidia-smi", "--query-"+kind+"="+fields, "--format=csv,noheader,nounits"],
            text=True).strip().splitlines()

    devices = query("gpu", "index,name,memory.used,utilization.gpu")
    need(len(devices) == 2 and not query("compute-apps", "pid"), "显卡数量或占用异常")
    for index, line in enumerate(devices):
        i, name, used, util = [e.strip() for e in line.split(",")]
        need(int(i) == index and name == "NVIDIA RTX 6000D" and int(used) < 300
             and int(util) < 5, "显卡有其他任务")
    need(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
         and os.environ.get("CUDA_DEVICE_ORDER") == "PCI_BUS_ID" and
         all(os.environ.get(k) == "1" for k in
             ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")), "启动环境不符")
    return devices
