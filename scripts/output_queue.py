"""03f 每阶段一次。外层仅用标准库，计入预检、切换、启动及进程退出。"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from receiver_queue import receipt

CPU = "check-gin"
CPU_LIMIT, GPU_LIMIT = 21600, 3600
BRANCH = "refs/remotes/origin/codex/stage1-output-calibration"
OUT = "gnntosnn-output-18ed42c"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def files(root, phase):
    names = [root/f"preflight-{phase}.json", root/f"runtime-{phase}.json"]
    if phase == CPU:
        names += [root/f"check-{i}.json" for i in (0, 1)]
    else:
        if phase == "100":
            names += [root/"sealed.json", *sorted((root/"selection").rglob("*.json"))]
        names += sorted((root/phase).rglob("*.json"))
    count = {CPU: 4, "100": 19, "101": 10}
    if len(names) != count[phase]:
        raise ValueError("阶段文件不齐")
    return {p.relative_to(root).as_posix(): digest(p) for p in names}


def checked(root, phase, commit):
    r = receipt(root, phase)
    expected = {CPU: CPU_LIMIT, "100": GPU_LIMIT}.get(phase)
    if phase == "101":
        first = checked(root, "100", commit)
        expected = GPU_LIMIT-first["seconds"]
        if first["end_ns"] > r["start_ns"] or len(r["publication"] or "") != 40:
            raise ValueError("确认早于首批或发布凭证缺失")
    elif r["publication"] is not None:
        raise ValueError("发布凭证出现在确认前")
    if (r["commit"] != commit or r["allowance"] != expected or r["seconds"] > expected
            or r["files"] != files(root, phase)):
        raise ValueError("版本、结果摘要或计时不符")
    if phase == "100" and checked(root, CPU, commit)["end_ns"] > r["start_ns"]:
        raise ValueError("正式搜索早于 CPU 核验")
    return r


def allowance(root, phase, commit):
    if phase == CPU:
        return CPU_LIMIT
    if phase not in ("100", "101"):
        raise ValueError("未知阶段")
    checked(root, CPU, commit)
    used = 0 if phase == "100" else checked(root, "100", commit)["seconds"]
    if GPU_LIMIT-used <= 15:
        raise TimeoutError("剩余占卡时长不足")
    return GPU_LIMIT-used


def identify(args):
    home = Path(os.environ["BASE"]).resolve(strict=True)
    if (args.node.resolve(strict=True) != home/"gnntosnn-if-e8d47d5"
            or args.receiver.resolve(strict=True) != home/"gnntosnn-receiver-94511ec7"
            or args.teachers.resolve(strict=True) != home/"gnntosnn-stage0"
            or (home/OUT).resolve() != home/OUT):
        raise ValueError("必须使用固定的个人结果根目录")
    args.out = home/OUT
    if (args.phase == "101") != bool(args.publication):
        raise ValueError("只有确认批需要已公开清单")
    for name in ("HEAD", BRANCH):
        if subprocess.check_output(["git", "rev-parse", name], text=True).strip() != args.commit:
            raise ValueError("执行代码不等于已推送的锁定提交")
    if subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"]):
        raise ValueError("请从干净的执行副本启动")


def work(args):
    pid = (args.out/f"queue-{args.phase}.started").read_text()
    if pid != str(os.getppid()):
        raise ValueError("工作进程必须由独占队列启动")
    from gnn2snn.stage0 import require_clean
    from output_calibration import execute
    require_clean()
    args.device = "cpu" if args.phase == CPU else "cuda"
    record = execute(args, args.commit)
    with (args.out/f"runtime-{args.phase}.json").open("x") as f:
        json.dump(dict(commit=args.commit, phase=args.phase, device=args.device, **record),
                  f, allow_nan=False)
        f.write("\n")


def supervise(args, command):
    begin, stamp = time.monotonic(), time.time_ns()
    left = allowance(args.out, args.phase, args.commit)
    if args.phase == CPU:
        args.out.mkdir(mode=0o700, exist_ok=False)
    path = args.out/f"queue-{args.phase}.json"
    if path.exists():
        raise FileExistsError(path)
    with path.with_suffix(".started").open("x") as f:
        f.write(str(os.getpid()))
    r = dict(phase=args.phase, commit=args.commit, start_ns=stamp, allowance=left,
             publication=args.publication, returncode=None, status="indeterminate")
    try:
        result = subprocess.run(command, timeout=left-12-(time.monotonic()-begin), check=False)
        r["returncode"] = result.returncode
        if result.returncode:
            raise RuntimeError("执行失败，保留现场并停止")
        r["files"] = files(args.out, args.phase)
        if time.monotonic()-begin >= left:
            raise TimeoutError("墙钟预算耗尽")
        r["status"] = "complete"
    finally:
        r.update(end_ns=time.time_ns(), seconds=time.monotonic()-begin)
        with path.open("x") as f:
            json.dump(r, f, allow_nan=False)
            f.write("\n")
        print(args.phase, r["status"], r["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=(CPU, "100", "101"))
    for key in ("data", "teachers", "stage", "node", "receiver"):
        parser.add_argument(key, type=Path)
    parser.add_argument("commit")
    parser.add_argument("--publication", help="101 需要已公开首批清单的 Git 提交")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    identify(options)
    if options.worker:
        work(options)
    else:
        supervise(options, [sys.executable, "-B", "-u", *sys.argv, "--worker"])
