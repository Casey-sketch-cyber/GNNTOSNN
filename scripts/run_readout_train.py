"""04o 的原机预检和训练入口。不含 W 评分和自动续跑路径。"""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

import direct_guard as guard
import readout_audit as audit
from direct_export import read
from gin_dose_budget import configure
from gin_learn import check_checkpoint, folders, read_row
from gin_noise import require
from gin_train_barrier import barrier, together
from gnn2snn.teachers.state import revision, sha256, versions
from if_scale_guard import any_pause, check_device, paused
from readout_budget import LANES, profile
from readout_data import NEW, OLD_REG, development, prepare, safe, sealed, sources
from readout_model import LOCK, PLANS, initial, waves
from readout_train import one

REMOTE = "refs/remotes/origin/codex/gcn-readout-sync"


def source():
    guard.check_sources()
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("gin_", "readout_", "run_readout", "if_scale", "batch_packed")):
            require(Path(module.__file__).resolve().parent == Path.cwd()/"scripts", "导入来源不符")
    commit = revision()
    require(subprocess.check_output(["git", "rev-parse", REMOTE], text=True).strip() == commit
            and all(sha256(Path(k)) == v for k, v in PLANS.items()), "代码或任务书不符")
    subprocess.run(["git", "merge-base", "--is-ancestor", LOCK, commit], check=True)
    subprocess.run(["git", "diff", "--quiet", "--no-renames", "--diff-filter=MDT", LOCK, "--",
                    "src", "scripts", "configs", "requirements", "tasks", "results"], check=True)
    sources()
    require(versions() == read(OLD_REG)["versions"], "原环境变化")
    subprocess.run(["lab-check", "--quiet"], check=True)
    return commit


def storage(root):
    base = guard.personal_dir()
    require(root == base/NEW/"fit" and shutil.disk_usage(base).free > 12*2**30
            and not (root.parent/"failed").exists() and not (root/"failed").exists(),
            "空间、目录或失败标记异常")
    for path in (root.parent, root):
        safe(path, 0o700)


def clear():
    require(all(not guard.gpu_pids(i) for i in (0, 1)), "起跑时需两张空卡")


def lane_train(lane, card, root, group, reg, gate):
    with together(gate):
        check_device(card)
        device = configure(card, lane)
        datasets = development(root, reg)
        gate.wait()
        for wave in waves(group, card):
            if not paused(root, card):
                sealed(root)
                if not one(wave[lane], root, reg, device, card, datasets):
                    require(paused(root, card), "提前退出但没有暂停标记")
                torch.cuda.empty_cache()
            # 即使有一路在本波前或波中请求暂停，各路也经过相同次数的屏障。
            gate.wait()


def at_card(root, commit, phase, card):
    check_device(card)
    require(read(root/"control"/(phase+".json"))["commit"] == commit, "提交变化")
    guard.write_record(root/"control"/f"{phase}{card}.json", dict(
        commit=commit, start_ns=time.time_ns(), phase=phase, card=card))
    if phase == "profile":
        require(guard.check_card()["card"] == card, "预检设备错误")
        guard.write_record(root/f"profile{card}.json",
                           dict(commit=commit, plans=PLANS, card=card, **profile(card)))
        return
    sealed(root)
    group, reg = audit.registration(root, commit, phase)
    torch.multiprocessing.spawn(lane_train, args=(card, root, group, reg, barrier(LANES)),
                                nprocs=LANES)


def pair(root, commit, phase):
    storage(root)
    require(source() == commit and not any_pause(root), "提交变化或有暂停")
    if phase != "confirm":
        clear()
    guard.write_record(root/"control"/(phase+".json"), dict(commit=commit, start_ns=time.time_ns()))
    children = []
    try:
        for card in (0, 1):
            children.append(subprocess.Popen(["lab-run", str(card), sys.executable, "-B", "-u",
                                              __file__, phase, "--card", str(card)]))
    finally:
        codes = [p.wait() for p in children]
    require(codes == [0, 0] and source() == commit and not (root/"failed").exists(),
            f"{phase} 中断 {codes}")


def check_models(root, commit, group):
    for job in group:
        row = read_row(root, job, commit)
        folder, _ = folders(root, job)
        require(folder.resolve(strict=True) == folder and sha256(folder/"last.pt") == row["last_sha256"],
                "断点路径或指纹变化")
        check_checkpoint(folder, row)
        state = torch.load(folder/"last.pt", map_location="cpu", weights_only=True)
        groups = state["optimizer"]["param_groups"]
        require(len(groups) == 1 and groups[0]["weight_decay"] == job.params.decay
                and groups[0]["eps"] == 1.e-8 and groups[0]["betas"] == (.9, .999)
                and not groups[0].get("decoupled_weight_decay", False), "优化器变化")


def coordinate(root, commit, phase):
    clear()
    require(not any_pause(root), "有暂停标记")
    if phase == "profile":
        pair(root, commit, phase)
        b = audit.budget(root, commit)
        guard.write_record(root/"budget.json", b)
        print("budget", b, flush=True)
        require(b["feasible"], "预检预算超限")
        return 0
    b = audit.budget(root, commit)
    require(phase == "train" and b["feasible"] and b == read(root/"budget.json"), "阶段或预检异常")
    guard.write_record(root/"data.json", prepare(root))
    for step, out, freeze in (("screen", "selected", audit.freeze_screen),
                              ("confirm", "frozen", audit.freeze)):
        sealed(root)
        group, reg = audit.make_registration(root, commit, step, time.time_ns())
        guard.write_record(root/(step+".json"), dict(reg, initial=initial(group)))
        pair(root, commit, step)
        if any_pause(root):
            print("paused; incomplete, no freeze", flush=True)
            return 75
        sealed(root)
        check_models(root, commit, group)
        record = freeze(root, commit, reconstruct=True)
        guard.write_record(root/(out+".json"), dict(record, frozen_ns=time.time_ns()))
        print(out, record["count"], sha256(root/(out+".json")), flush=True)
    return 0


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("profile", "train", "screen", "confirm"))
    cli.add_argument("--card", type=int, choices=(0, 1))
    args = cli.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    guard.thread_counts()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1", "线程或确定性环境错误")
    commit = source()
    root = guard.personal_dir()/NEW/"fit"
    require(root.resolve() == root, "路径异常")
    if args.card is None:
        require(not os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_initialized()
                and args.phase in ("profile", "train"), "协调器不得使用 CUDA 或直接选择子阶段")
        if args.phase == "profile":
            clear()
            root.parent.mkdir(mode=0o700, exist_ok=True)
            safe(root.parent, 0o700)
            root.mkdir(mode=0o700, exist_ok=False)
    storage(root)
    if args.card is not None:
        try:
            at_card(root, commit, args.phase, args.card)
        except BaseException:
            (root/"failed").touch()
            raise
        return 0
    with (root/"control.lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_NB | fcntl.LOCK_EX)
        return coordinate(root, commit, args.phase)


if __name__ == "__main__":
    sys.exit(main())
