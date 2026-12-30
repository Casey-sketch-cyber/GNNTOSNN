"""04m 原服务器入口。预检、训练、单次 H、诊断各自独占，不自动重试。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

import direct_guard as guard
import gcn_scale_audit as audit
from direct_export import read
from gcn_scale import BASE, LOCK, NEW, PLAN, PLAN_SHA, SEAL, build, check_initial, jobs, waves
from gcn_scale_budget import LANES, profile
from gin_dose import for_card
from gin_dose_budget import configure
from gin_dose_data import checked, development, prepare, unlock
from gin_dose_train import holdout, learn, replay
from gin_fair import EVIDENCE
from gin_fit import OLD
from gin_learn import check_checkpoint, folders, read_row
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash
from gin_train_barrier import barrier, together
from gnn2snn.teachers.state import revision, sha256, versions

REMOTE = "refs/remotes/origin/codex/gcn-spike-scale"
PHASES = ("profile", "train", "holdout", "diagnose")


def source():
    guard.check_sources()
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("gin_", "gcn_scale", "batch_packed", "collect_gin_")):
            require(Path(module.__file__).resolve().parent == Path.cwd()/"scripts", "导入来源不符")
    commit = revision()
    require(subprocess.check_output(["git", "rev-parse", REMOTE], text=True).strip() == commit
            and lf(PLAN) == PLAN_SHA and versions() == read(EVIDENCE)["versions"], "代码或环境不符")
    subprocess.run(["git", "merge-base", "--is-ancestor", LOCK, commit], check=True)
    subprocess.run(["git", "diff", "--quiet", "--no-renames", "--diff-filter=MDT", BASE, "--",
                    "src", "scripts", "configs", "requirements", "tasks", "results"], check=True)
    return commit


def storage(base, root):
    subprocess.run(["lab-check", "--quiet"], check=True)
    require(root.resolve(strict=True) == base/NEW and root.stat().st_uid == os.getuid()
            and root.stat().st_mode & 0o777 == 0o700 and shutil.disk_usage(base).free > 12*2**30
            and (base/OLD).resolve(strict=True) == base/OLD and (base/OLD).stat().st_uid == os.getuid()
            and lf(base/OLD/"seal.json") == SEAL, "个人目录、旧封存或可用空间不符")


def lane_train(lane, card, root, reg, gate):
    with together(gate):
        device = configure(card, lane)
        data = development(root/"data", reg["data"])
        for group in waves(card):
            job = group[lane]
            require(not (root/"failed").exists() and not (root/"frozen.json").exists()
                    and (root/"data/H.pt").stat().st_mode & 0o777 == 0
                    and guard.check_card()["card"] == card, "训练停止、留出已开或设备改变")
            learn(job, root, reg, device, card, data, builder=build)
            replay(root, job, reg, device, card, data, builder=build)
            print("reloaded", job.key, flush=True)
            torch.cuda.empty_cache()


def at_card(root, commit, phase, card):
    require(not (root/"failed").exists() and guard.check_card()["card"] == card
            and read(root/"control"/(phase+".json"))["commit"] == commit
            and read(root/"origin.json")["commit"] == commit, "设备或阶段不匹配")
    guard.write_record(root/"control"/f"{phase}{card}.json", dict(commit=commit, card=card,
                                                              phase=phase, start_ns=time.time_ns()))
    if phase == "profile":
        guard.write_record(root/f"profile{card}.json", dict(commit=commit, card=card, **profile(card)))
        return
    reg = audit.registration(root, commit)
    if phase == "train":
        torch.multiprocessing.spawn(lane_train, args=(card, root, reg, barrier(LANES)), nprocs=LANES)
        return
    if phase == "diagnose":
        from gcn_scale_probe import run
        run(root, reg, card, configure(card, 0))
        return
    require(phase == "holdout", "未知阶段")
    fingerprint = content_hash(audit.verified(root, commit))
    require(read(root/"control"/"opened.json")["frozen"] == fingerprint, "H 未绑定本次冻结")
    device = configure(card, 0)
    items = checked(root/"data/H.pt", reg["data"]["splits"]["H"])
    for job in for_card(jobs(), card):
        require(not (root/"failed").exists() and guard.check_card()["card"] == card, "停止评估")
        holdout(root, job, reg, device, card, items, fingerprint, builder=build)
        print("held", job.key, flush=True)


def clear():
    require(all(not guard.gpu_pids(i) for i in (0, 1)), "两卡当前有其他计算任务")


def pair(root, commit, phase):
    require(phase in PHASES and source() == commit, "源码或阶段不符")
    storage(guard.personal_dir(), root)
    clear()
    guard.write_record(root/"control"/(phase+".json"), dict(commit=commit, start_ns=time.time_ns()))
    children = []
    try:
        for card in (0, 1):
            args = ["lab-run", str(card), sys.executable, "-B", "-u", __file__, phase,
                    "--card", str(card)]
            children.append(subprocess.Popen(args))
    finally:
        codes = [proc.wait() for proc in children]
    require(codes == [0, 0] and not (root/"failed").exists() and source() == commit,
            f"{phase} 中断 {codes}")


def check_models(root, commit):
    for job in jobs():
        row = read_row(root, job, commit)
        folder, _ = folders(root, job)
        require(folder.resolve(strict=True) == folder and sha256(folder/"last.pt") == row["last_sha256"],
                "断点路径或指纹变化")
        check_checkpoint(folder, row)


def coordinate(root, commit, phase):
    require(not (root/"failed").exists(), "存在异常记录，暂停复查")
    clear()
    prior = audit.legacy()
    if phase == "profile":
        initial = check_initial()
        audit.check_previous(initial, {})
        guard.write_record(root/"origin.json", dict(commit=commit, lock=LOCK, plan=PLAN_SHA,
                                                    start_ns=time.time_ns(), prior=prior))
        pair(root, commit, phase)
        b = audit.budget(root, commit)
        guard.write_record(root/"budget.json", b)
        print("estimated hours", b["wall"], "feasible", b["feasible"], flush=True)
        return
    require(read(root/"origin.json")["prior"] == prior, "旧凭据改变")
    if phase == "train":
        b = audit.budget(root, commit)
        require(b["feasible"] and b == read(root/"budget.json")
                and not (root/"registration.json").exists() and not (root/"data").exists(),
                "预算不合格或重复启动")
        initial = check_initial()
        audit.check_previous(initial, {})
        start = time.time_ns()
        data = prepare(guard.personal_dir(), root/"data")
        audit.compare_data(data, prior["data"])
        reg = dict(commit=commit, plan=PLAN_SHA, plan_commit=LOCK, budget=content_hash(b),
                   start_ns=start, initial=initial, data=data, versions=versions())
        guard.write_record(root/"registration.json", reg)
        pair(root, commit, phase)
        check_models(root, commit)
        frozen = audit.freeze(root, commit)
        guard.write_record(root/"frozen.json", dict(frozen, frozen_ns=time.time_ns()))
        print("frozen", sha256(root/"frozen.json"), flush=True)
        return
    check_models(root, commit)
    if phase == "diagnose":
        from gcn_scale_probe import finish
        require(read(root/"seal.json") == audit.finish(root, commit), "必须先封存 H")
        pair(root, commit, phase)
        guard.write_record(root/"diagnostics.json", finish(root, commit))
        print("diagnosed", sha256(root/"diagnostics.json"), flush=True)
        return
    require(phase == "holdout" and not any((root/x).exists()
            for x in ("opened", "holdout", "seal.json", "control/opened.json")), "H 已开始或阶段错误")
    frozen = audit.verified(root, commit)
    clear()
    mark = dict(frozen=content_hash(frozen), start_ns=time.time_ns(), commit=commit)
    guard.write_record(root/"control"/"opened.json", mark)
    reg = audit.registration(root, commit)
    unlock(root/"data", reg["data"], mark["frozen"], content_hash(read(root/"frozen.json")))
    pair(root, commit, phase)
    check_models(root, commit)
    guard.write_record(root/"seal.json", audit.finish(root, commit))
    print("sealed", sha256(root/"seal.json"), flush=True)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=PHASES)
    parser.add_argument("--card", type=int, choices=(0, 1))
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    guard.thread_counts()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1", "进程启动环境不符")
    base, commit = guard.personal_dir(), source()
    root = base/NEW
    if args.card is None and args.phase == "profile":
        clear()
        root.mkdir(mode=0o700, exist_ok=False)
    storage(base, root)
    if args.card is not None:
        try:
            at_card(root, commit, args.phase, args.card)
        except BaseException:
            (root/("diagnostic_failed" if args.phase == "diagnose" else "failed")).touch()
            raise
    else:
        require(not os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_initialized(),
                "协调器不得使用 CUDA")
        with (root/"control.lock").open("a") as fd:
            fcntl.flock(fd, fcntl.LOCK_NB | fcntl.LOCK_EX)
            coordinate(root, commit, args.phase)


if __name__ == "__main__":
    main()
