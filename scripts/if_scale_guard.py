"""04n 正式训练的本卡负载检查。只读外来进程利用率，不记录身份。"""
import os
from pathlib import Path
from statistics import fmean
import subprocess
import time

import direct_guard as guard
from gin_noise import require


def smi(*args):
    return subprocess.check_output(["nvidia-smi", *args], text=True, timeout=15).strip()


def check_device(card):
    require(card in (0, 1), "物理卡非法")
    uuid = smi("-i", str(card), "--query-gpu=uuid", "--format=csv,noheader")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") in (str(card), uuid) and uuid.startswith("GPU-"),
            "进程可见设备与登记不一致")


def external(card):
    rows = smi("-i", str(card), "--query-compute-apps=pid,used_gpu_memory",
               "--format=csv,noheader,nounits")
    others = {}
    for line in rows.splitlines():
        pid, size = map(int, line.split(","))
        proc = Path("/proc")/str(pid)
        if proc.stat().st_uid == os.getuid() and (proc/"cwd").resolve(strict=True) == Path.cwd():
            continue
        require(size >= 0, "未知显存")
        others[pid] = size
    return others


def sm_total(raw, card, pids):
    groups = {pid: [] for pid in pids}
    for line in raw.splitlines():
        fields = line.split()
        if not fields or fields[0] == "#" or fields[0].startswith("#"):
            continue
        require(len(fields) >= 4 and int(fields[0]) == card, "pmon 输出不属于本卡")
        if fields[1] != "-" and int(fields[1]) in groups:
            value = 0 if fields[3] == "-" else int(fields[3])
            require(0 <= value <= 100, "SM 比例异常")
            groups[int(fields[1])].append(value)
    require(groups and all(len(seq) == 3 for seq in groups.values()), "三次采样进程不齐")
    return sum(sum(seq) for seq in groups.values())/3.


def sample(card):
    free = int(smi("-i", str(card), "--query-gpu=memory.free", "--format=csv,noheader,nounits"))
    if free < 12*1024:
        return dict(free=free, loads=None, sm=None)
    first = external(card)
    if not first:
        return dict(free=free, loads=0, sm=0.)
    raw = smi("pmon", "-i", str(card), "-s", "um", "-c", "3")
    second = external(card)
    require(first.keys() == second.keys(), "外来进程变化")
    free = min(free, int(smi("-i", str(card), "--query-gpu=memory.free",
                             "--format=csv,noheader,nounits")))
    return dict(free=free, loads=max(sum(first.values()), sum(second.values())),
                sm=sm_total(raw, card, first))


def pressure(card, history, expected, *, reader=sample, wait=time.sleep):
    ratio = (fmean(h["train_seconds"]+h["val_seconds"] for h in history[-20:])/expected
             if len(history) >= 20 else None)
    checks = []
    for attempt in range(2):
        for i in range(3):
            try:
                obs = reader(card)
                break
            except (OSError, ValueError, subprocess.SubprocessError):
                if i == 2:
                    return "query", checks
                wait(1)
        checks.append(dict(ns=time.time_ns(), ratio=ratio, **obs))
        if obs["free"] < 12*1024:
            return "memory", checks
        if obs["loads"] == 0 and obs["sm"] == 0:
            return None, checks
        if (obs["loads"] <= 8*1024 and obs["free"] >= 16*1024 and obs["sm"] <= 25
                and (ratio is None or ratio <= 1.5)):
            return None, checks
        if not attempt:
            wait(60)
    return "busy", checks


def paused(root, card):
    return (root/f"pause{card}").exists()


def any_pause(root):
    return any(paused(root, card) for card in (0, 1))


def can_run(root, card, job, history, reg, stage):
    if paused(root, card):
        return False
    start = time.time_ns()
    reason, checks = pressure(card, history, reg["seconds"][job.tag])
    if reason:
        (root/f"pause{card}").touch()
    event = dict(card=card, key=job.key, stage=stage, epoch=len(history), begin_ns=start,
                 end_ns=time.time_ns(), reason=reason, checks=checks)
    guard.write_record(root/"pressure"/f"{job.key}-{stage}-{len(history)}.json", event)
    return not paused(root, card)
