"""04e 只训练和选参，不在此入口访问测试集。"""
import argparse
import math
import os
import subprocess
from functools import cache
from pathlib import Path

import torch

import direct_guard as guard
from direct_export import read
from gin_inputs import DATASET, devdata, make_loader, packed
from gin_learn import data_pair, learn, network, optimizer, read_row
from gin_study import (ARMS, CONFIRM, EXTRA, ORIGINAL, PLAN, RESULTS, SWEEP,
                       content_hash, control, family, finalists, jobs, matrix,
                       screening, winner)
from gnn2snn.teachers.engine import epoch_pass
from gnn2snn.teachers.state import revision, seed_all, sha256, versions

NAME = "gnntosnn-04e-paired"
INPUT_SHA = "f5e27c860b3ec4f4e41319d81f136a5c44370faf91ce908cd102937dfb1ec9d1"
EVIDENCE = RESULTS / "inputs.json"
PHASES = ("screen", "final", "base", "best", "extra", "sweep", "base-final")


def source():
    guard.check_sources()
    head = revision()
    ref = "refs/remotes/origin/codex/gin-verify"
    if subprocess.check_output(["git", "rev-parse", ref], text=True).strip() != head:
        raise RuntimeError("服务器代码未锁定到移交的远端提交")
    subprocess.run(["git", "diff", "--exit-code", ORIGINAL, "HEAD", "--",
                    "src/gnn2snn/teachers", "src/gnn2snn/direct_train", "src/gnn2snn/graphs",
                    "src/gnn2snn/config.py", "requirements", "configs/cifar10-sp"], check=True)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", str(PLAN), str(EVIDENCE)], check=True)
    return head


def registry(base, commit, create=False):
    root = base / NAME
    record = base / (NAME + ".register.json")
    proof = base / "gnntosnn-04e-inputs.json"
    if sha256(proof) != INPUT_SHA or sha256(EVIDENCE) != INPUT_SHA:
        raise RuntimeError("逐批核验凭据不同")
    checked = read(proof)
    if checked["matrix"] != matrix() or checked["versions"] != versions():
        raise ValueError("试验矩阵或环境有变化")
    meta = dict(commit=commit, plan=sha256(PLAN), matrix=content_hash(matrix()),
                inputs=INPUT_SHA, name=NAME)
    if create:
        if record.exists() or record.is_symlink():
            raise FileExistsError(record)
        root.mkdir(mode=0o700, exist_ok=False)
        (root / "logs").mkdir()
        guard.write_record(record, meta)
    if (root.resolve(strict=True) != root or root.stat().st_uid != os.getuid()
            or record.is_symlink() or read(record) != meta):
        raise ValueError("04e 登记不符")
    return root


def inputs(data):
    if data.resolve(strict=True) != data:
        raise ValueError("数据目录不符")
    paths = {row["split"]: row["file"] for row in read(EVIDENCE)["splits"]}
    if set(paths) != {"train", "val"}:
        raise ValueError("划分凭据不全")
    for split, value in paths.items():
        if sha256(data / "CIFAR10" / "processed" / f"{split}_data.pt") != value:
            raise ValueError("数据文件在逐批核验后发生变化")


def selection(score):
    return {a: winner(a, score) for a in ARMS} | {EXTRA: winner("gin-a", score, True)}


def schedule(arm, phase, score):
    seeds = CONFIRM[family(arm)]
    base = jobs(arm, [control(arm)], seeds)
    if phase == "screen":
        return screening(arm, arm == "gin-a")
    if phase == "base":
        return base
    if phase in ("final", "base-final"):
        group = finalists(arm, score)
        if arm == "gin-a":
            group.extend(finalists(arm, score, True))
        return list(dict.fromkeys(group + (base if phase == "base-final" else [])))
    if phase == "extra" and arm != "gin-a":
        raise ValueError("未定义的扩大搜索")
    best = winner(arm, score, phase == "extra")
    if phase in ("best", "extra"):
        return jobs(arm, [best], seeds)
    if phase == "sweep" and arm.endswith("-s"):
        return [j for t in reversed(SWEEP) for j in jobs(arm, [best], seeds[:2], t)]
    raise ValueError("未定义的组别")


def score_reader(root, commit):
    @cache
    def score(job):
        if job.stage == "confirm":
            raise ValueError("不能按确认结果选参")
        return read_row(root, job, commit)["val_score"]
    return score


def calibrate(root, data, arm, commit, device, card):
    path = root / "timing" / f"{arm}.json"
    if path.exists() or path.with_suffix(".pending").exists():
        raise FileExistsError(path)
    job = jobs(arm, [control(arm)], [CONFIRM[family(arm)][0]])[0]
    cfg = job.config()
    ds = packed(devdata(data, "train"))
    seed_all(799)
    loader = make_loader(ds, cfg.batch_size, torch.Generator().manual_seed(799))
    model = network(job, cfg).to(device)
    opt, scheduler = optimizer(model, cfg)
    times = []
    for i in range(4):
        if guard.check_card()["other_processes"]:
            raise RuntimeError("标定卡被占用")
        if i == 1:
            torch.cuda.reset_peak_memory_stats()
        seconds = epoch_pass(model, loader, cfg, device, opt)["seconds"]
        if not math.isfinite(seconds) or seconds <= 0 or guard.check_card()["other_processes"]:
            raise RuntimeError("训练耗时或标定卡占用异常")
        times.append(seconds)
        if cfg.plus:
            scheduler.step()
    item = dict(commit=commit, arm=arm, card=card, seed=799, control=job.index,
                seconds=times, peak_bytes=torch.cuda.max_memory_allocated(),
                nominal_seconds=sum(times[1:])/3)
    guard.write_record(path, item)
    print("calibrated", arm, times, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "timing", "train"))
    cli.add_argument("arm", choices=ARMS, nargs="?")
    cli.add_argument("phase", choices=PHASES, nargs="?")
    cli.add_argument("--lane", type=int, default=0)
    cli.add_argument("--width", type=int, default=1)
    args = cli.parse_args()
    if (not 0 <= args.lane < args.width <= 8 or
            (args.action == "register") != (args.arm is None)
            or (args.action == "train") != (args.phase is not None)):
        cli.error("子命令、模型、阶段或并发范围错误")
    torch.set_num_threads(1)
    guard.thread_counts()
    commit, base = source(), guard.personal_dir()
    data = base / "cache/gnntosnn-stage0/graphs"
    guard.check_storage(data, DATASET, base)
    inputs(data)
    root = registry(base, commit, create=args.action == "register")
    if args.action == "register":
        print("registered", commit, flush=True)
        return
    if (root / "freeze.json").exists():
        raise RuntimeError("确认矩阵已封存，禁止继续训练")
    info = guard.check_card()
    card, device = info["card"], torch.device("cuda")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA RTX 6000D":
        raise RuntimeError("需要一张 RTX 6000D")
    if args.action == "timing":
        with guard.held_locks(root, "timing", args.arm):
            calibrate(root, data, args.arm, commit, device, card)
        return
    group = schedule(args.arm, args.phase, score_reader(root, commit))
    portion = group[args.lane::args.width]
    if not portion:
        print("empty lane", args.lane)
        return
    pair = data_pair(data)
    for job in portion:
        with guard.held_locks(root, "train", job.key):
            if ((root / "freeze.json").exists() or source() != commit
                    or registry(base, commit) != root or guard.check_card()["card"] != card):
                raise RuntimeError("提交、登记、设备或封存状态改变")
            guard.check_storage(data, DATASET, root)
            learn(job, root, commit, device, card, pair)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
