"""一次性串行队列。外层仅用标准库，计时包含 PyTorch 初始化、教师切换和退出。"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

LIMIT = 10_800


def receipt(out, phase):
    r = json.loads((out/f"queue-{phase}.json").read_bytes())
    if (r["phase"] != phase or r["status"] != "complete" or r["returncode"] != 0
            or not 0 < r["seconds"] < float("inf")
            or r["end_ns"] <= r["start_ns"]
            or abs((r["end_ns"]-r["start_ns"])/1e9-r["seconds"]) > 1):
        raise ValueError("前置阶段未成功或计时异常")
    return r


def budget(out, phase):
    if phase == "check-gin":
        return None
    if phase not in ("100", "101"):
        raise ValueError("只准固定训练图")
    receipt(out, "check-gin")
    elapsed = 0 if phase == "100" else receipt(out, "100")["seconds"]
    left = LIMIT-elapsed
    if left <= 10:
        raise TimeoutError("总预算不足")
    return left


def work(args):
    import torch
    from receiver_io import old_floor, prerequisites
    from receiver_timing import cpu_check, gpu_teacher
    from audit_receiver import release, validate_teacher
    from gnn2snn.receiver_gate import CASES
    from gnn2snn.stage0 import require_clean
    from gnn2snn.teachers.state import revision

    if (args.out/f"queue-{args.phase}.started").read_text() != str(os.getppid()):
        raise ValueError("必须由独占队列启动")
    require_clean()
    commit = revision()
    args.device = "cpu" if args.phase == "check-gin" else "cuda"
    if commit != args.commit:
        raise ValueError("锁定代码版本不符")
    old_floor()
    if args.phase == "check-gin":
        for i in range(2):
            cpu_check(args, i, commit)
        prerequisites(args.out, commit)
        return
    checks = prerequisites(args.out, commit)
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA RTX 6000D":
        raise ValueError("必须单卡且型号不变")
    prior = None
    if args.phase == "101":
        prior = release(args.out, commit, args.published)
    for i, (cell, seed) in enumerate(CASES):
        prev = None if prior is None else prior[i]
        result = gpu_teacher(args, i, commit, checks, prev)
        validate_teacher(result, commit, args.phase, cell, seed, checks, prev)


def supervise(args, command):
    if (args.phase == "101") != bool(args.published):
        raise ValueError("仅确认批必须提供已发布清单")
    left = budget(args.out, args.phase)
    stamp = args.out/f"queue-{args.phase}.started"
    record = stamp.with_suffix(".json")
    if record.exists():
        raise FileExistsError(record)
    with stamp.open("x") as f:
        f.write(str(os.getpid()))
    begin = time.monotonic()
    r = dict(phase=args.phase, commit=args.commit, start_ns=time.time_ns(), allowance=left,
             returncode=None, status="indeterminate")
    try:
        # 留出十秒用于退出、写入计时凭证及外部终止。无自动重试。
        result = subprocess.run(command, timeout=None if left is None else left-10, check=False)
        r["returncode"] = result.returncode
        if result.returncode:
            raise RuntimeError("工作进程失败，保留现场")
        if left is not None and time.monotonic()-begin >= left:
            raise TimeoutError("总预算耗尽")
        r["status"] = "complete"
    finally:
        r.update(end_ns=time.time_ns(), seconds=time.monotonic()-begin)
        with record.open("x") as f:
            json.dump(r, f, allow_nan=False)
            f.write("\n")
        print(r, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check-gin", "100", "101"))
    for k in ("data", "teachers", "stage", "node", "out"):
        parser.add_argument(k, type=Path)
    parser.add_argument("commit")
    parser.add_argument("--published", type=Path)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    opts = parser.parse_args()
    if opts.worker:
        work(opts)
    else:
        supervise(opts, [sys.executable, "-u", *sys.argv, "--worker"])
