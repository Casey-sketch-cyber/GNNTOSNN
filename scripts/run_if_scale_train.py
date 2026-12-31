"""04n 原机分阶段执行。预检、训练、留出须分开调用，没有自动重试入口。"""
import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time

import torch

import direct_guard as guard
import if_scale_audit as audit
from direct_export import read
from gin_dose import for_card
from gin_dose_budget import configure
from gin_dose_data import checked
from gin_dose_train import holdout
from gin_learn import check_checkpoint, folders, read_row
from gin_noise import require
from gin_study import content_hash
from gin_train_barrier import barrier, together
from gnn2snn.teachers.state import sha256, versions
from if_scale_budget import LANES, profile
from if_scale_data import NEW, OLD, fit_set, previous
from if_scale_guard import any_pause, check_device, paused
from if_scale_model import (LOCK, PLAN_SHA, PROBE_RESULT, SPLIT_SHA, build, initial, jobs, waves)
from if_scale_train import one
from run_if_scale_probe import source as probe_source


def source():
    commit = probe_source()
    subprocess.run(["git", "merge-base", "--is-ancestor", LOCK, commit], check=True)
    require(audit.source_data()["versions"] == versions(), "环境异常")
    return commit


def storage(root):
    base = guard.personal_dir()
    require(root.resolve(strict=True) == base/NEW/"fit"
            and all(p.stat().st_uid == os.getuid() and p.stat().st_mode & 0o777 == 0o700
                    for p in (root, root.parent, root.parent/"data"))
            and shutil.disk_usage(base).free > 12*2**30
            and not (root.parent/"failed").exists() and not (root/"failed").exists()
            and sha256(root.parent/"registration.json") == SPLIT_SHA
            and sha256(root.parent/"probe-summary.json") == PROBE_RESULT,
            "诊断记录、空间或目录异常")


def sealed(root):
    path = root.parent/"data/U.pt"
    require(path.resolve(strict=True) == path and path.stat().st_uid == os.getuid()
            and path.stat().st_mode & 0o777 == 0 and not (root/"release.json").exists()
            and not (root/"opened").exists() and not (root/"holdout").exists()
            and not (root/"seal.json").exists(), "U 已开启")
    return path


def development(root, reg):
    sealed(root)
    data = fit_set(root.parent, reg["data"])
    path = guard.personal_dir()/OLD/"data/V.pt"
    require(path.stat().st_mode & 0o777 == 0o400, "原 V 异常")
    return data, checked(path, previous()["V"])


def lane_train(lane, card, root, reg, gate):
    with together(gate):
        check_device(card)
        device = configure(card, lane)
        datasets = development(root, reg)
        for group in waves(card, reg["with_g"]):
            if paused(root, card) or not one(group[lane], root, reg, device, card, datasets):
                break
            torch.cuda.empty_cache()


def at_card(root, commit, phase, card):
    check_device(card)
    require(read(root/"control"/(phase+".json"))["commit"] == commit, "提交变化")
    guard.write_record(root/"control"/f"{phase}{card}.json", dict(
        commit=commit, start_ns=time.time_ns(), phase=phase, card=card))
    if phase == "profile":
        sealed(root)
        require(guard.check_card()["card"] == card, "预检设备错误")
        guard.write_record(root/f"profile{card}.json",
                           dict(commit=commit, plan=PLAN_SHA, card=card, **profile(card)))
        return
    reg = audit.registration(root, commit)
    if phase == "train":
        torch.multiprocessing.spawn(lane_train, args=(card, root, reg, barrier(LANES)), nprocs=LANES)
        return
    require(phase == "holdout" and not any_pause(root), "阶段异常或有暂停")
    frozen = audit.verified(root, commit)
    mark = read(root/"release.json")
    fingerprint = content_hash(frozen)
    require(mark["commit"] == commit and mark["frozen"] == fingerprint
            and mark["start_ns"] > frozen["frozen_ns"], "解封与冻结不符")
    data = checked(root.parent/"data/U.pt", reg["data"]["splits"]["U"])
    device = configure(card, 0)
    for job in for_card(jobs(reg["with_g"]), card):
        # 双空卡由协调器在起跑前核对。一次性评估中仅查本进程归属与错误标记。
        check_device(card)
        require(not (root/"failed").exists(), "停止评估")
        holdout(root, job, reg, device, card, data, fingerprint, builder=build)
        print("held", job.key, flush=True)


def clear():
    require(all(not guard.gpu_pids(i) for i in (0, 1)), "起跑时需两张空卡")


def pair(root, commit, phase):
    storage(root)
    require(source() == commit and not any_pause(root), "提交变化或有暂停")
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


def check_models(root, commit):
    reg = audit.registration(root, commit)
    for job in jobs(reg["with_g"]):
        row = read_row(root, job, commit)
        folder, _ = folders(root, job)
        require(folder.resolve(strict=True) == folder and sha256(folder/"last.pt") == row["last_sha256"],
                "断点路径或指纹变化")
        check_checkpoint(folder, row)
        state = torch.load(folder/"last.pt", map_location="cpu", weights_only=True)
        groups = state["optimizer"]["param_groups"]
        decay = [job.params.decay]
        if job.arm in ("P2", "P8"):
            decay.append(job.params.decay/job.d**2)
        require([g["weight_decay"] for g in groups] == decay
                and all(g["eps"] == 1.e-8 for g in groups)
                and len({g["lr"] for g in groups}) == 1, "实际优化器分组变化")


def coordinate(root, commit, phase):
    clear()
    require(not any_pause(root), "已暂停，不自动恢复")
    if phase == "profile":
        sealed(root)
        pair(root, commit, phase)
        b = audit.budget(root, commit)
        guard.write_record(root/"budget.json", b)
        print("budget", b, flush=True)
        require(b["feasible"], "预检预算超限")
    elif phase == "train":
        sealed(root)
        reg = audit.make_registration(root, commit, time.time_ns())
        reg["initial"] = initial(reg["with_g"])
        guard.write_record(root/"registration.json", reg)
        pair(root, commit, phase)
        if any_pause(root):
            print("paused; incomplete, no freeze", flush=True)
            return 75
        sealed(root)
        check_models(root, commit)
        frozen = audit.freeze(root, commit, reconstruct=True)
        guard.write_record(root/"frozen.json", dict(frozen, frozen_ns=time.time_ns()))
        print("frozen", frozen["count"], sha256(root/"frozen.json"), flush=True)
    else:
        require(phase == "holdout", "阶段错误")
        path = sealed(root)
        check_models(root, commit)
        frozen = audit.verified(root, commit)
        require(frozen["count"] == len(jobs(audit.registration(root, commit)["with_g"])), "清单有缺")
        clear()
        guard.write_record(root/"release.json", dict(frozen=content_hash(frozen), commit=commit,
                                                      start_ns=time.time_ns()))
        path.chmod(0o400)
        checked(path, audit.source_data()["data"]["splits"]["U"])
        pair(root, commit, phase)
        check_models(root, commit)
        guard.write_record(root/"seal.json", audit.finish(root, commit))
        print("sealed", sha256(root/"seal.json"), flush=True)
    return 0


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("profile", "train", "holdout"))
    cli.add_argument("--card", type=int, choices=(0, 1))
    args = cli.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    guard.thread_counts()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1", "线程或确定性环境错误")
    commit = source()
    base = guard.personal_dir()
    root = base/NEW/"fit"
    require(root.resolve() == root, "路径异常")
    if args.card is None:
        require(not os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_initialized(),
                "协调器不得使用 CUDA")
        if args.phase == "profile":
            clear()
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
