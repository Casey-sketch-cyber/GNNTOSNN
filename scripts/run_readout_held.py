"""04o 联合冻结、一次前向与离线计分分离。无覆盖、续接或重评入口。"""
import argparse
import fcntl
import os
import shutil
import subprocess
import sys
import time

import numpy as np
import scipy
import torch

import direct_guard as guard
from direct_export import read
from gin_dose import for_card
from gin_dose_budget import configure
from gin_dose_data import checked
from gin_noise import require
from gin_study import content_hash
from gnn2snn.teachers.state import sha256
from if_scale_guard import any_pause, check_device, pressure
import readout_audit as models
from readout_data import NEW, safe, sealed
from readout_edges import SOURCE, library
from readout_held import capture, score
from readout_held_trial import TRIAL_DIR, artificial, rehearse, scenarios, validate
from readout_probe import TRAIN
from readout_seal import capture_manifest, finish, joint, verify_capture, verify_joint
from run_readout_probes import fixed_sources
from run_readout_train import check_models, clear, source, storage


def review_code(probe, commit):
    reg = read(probe/"registration.json")
    subprocess.run(["git", "merge-base", "--is-ancestor", reg["commit"], commit], check=True)
    subprocess.run(["git", "diff", "--quiet", "--no-renames", "--diff-filter=MDT",
                    reg["commit"], commit, "--", "src", "scripts", "configs", "requirements",
                    "tasks", "results"], check=True)
    require(sha256(probe/"edges.so") == reg["library"] and sha256(SOURCE) == reg["code"]
            and reg["numpy"] == np.__version__ and reg["scipy"] == scipy.__version__,
            "归约库或求解环境变化")


def worker(fit, probe, folder, commit, card, *, trial=False):
    check_device(card)
    guard.write_record(folder/f"worker{card}.json", dict(commit=commit, card=card, ns=time.time_ns()))
    device = configure(card, 0)
    lib = library(probe/"edges.so")
    if trial:
        sealed(fit)
        require(folder == fit.parent/TRIAL_DIR, "预演目录错误")
        group, w, cases = scenarios(card), artificial(card), []
    else:
        require(folder == fit.parent/"evaluation", "前向目录错误")
        record = verify_joint(fit, probe, folder, commit)
        mark = read(fit/"release.json")
        require(mark["joint"] == content_hash(record) and mark["commit"] == commit
                and mark["start_ns"] > record["joint_ns"], "W 未经登记")
        group, reg = models.registration(fit, TRAIN, "confirm")
        w = checked(safe(fit.parent/"data/W.pt", 0o400), reg["data"]["splits"]["W"])
    for job in for_card(group, card):
        check_device(card)
        reason, observations = pressure(card, [], 1.)
        guard.write_record(folder/"pressure"/(job.key+".json"),
                           dict(card=card, key=job.key, checks=observations, reason=reason))
        require(not reason and not (folder/"failed").exists(), "压力超限或故障，停止后续前向")
        if trial:
            cases.append(rehearse(folder, job, commit, w, device, lib))
        else:
            capture(fit, folder, job, reg, mark, w, device, lib)
            print("captured", job.key, flush=True)
    if trial:
        sealed(fit)
        guard.write_record(folder/f"result{card}.json", dict(synthetic=True, commit=commit,
            card=card, cases=cases, peak_bytes=torch.cuda.max_memory_allocated(device)))


def both(folder, phase):
    children = []
    try:
        for card in (0, 1):
            children.append(subprocess.Popen(["lab-run", str(card), sys.executable, "-B", "-u",
                                              __file__, phase, "--card", str(card)]))
    finally:
        codes = [p.wait() for p in children]
    require(codes == [0, 0] and not (folder/"failed").exists(), f"前向中断 {codes}")


def once(fit, probe, folder, commit):
    path = sealed(fit)
    record = verify_joint(fit, probe, folder, commit, parameters=True)
    require({p.name for p in folder.iterdir()} == {"joint.json"}
            and shutil.disk_usage(fit).free > 20*2**30, "目录非空或空间不足")
    group, reg = models.registration(fit, TRAIN, "confirm")
    check_models(fit, TRAIN, group)
    clear()
    guard.write_record(fit/"release.json", dict(commit=commit, joint=content_hash(record),
                                                 start_ns=time.time_ns()))
    try:
        path.chmod(0o400)
        require(sha256(path) == reg["data"]["splits"]["W"]["file"], "W 摘要变化")
        both(folder, "capture")
    finally:
        path.chmod(0)
    safe(path, 0)
    require(commit == source(), "执行中程序变化")
    check_models(fit, TRAIN, group)
    require({p.name for p in (folder/"raw").iterdir()} == {j.key+".npz" for j in group},
            "图级结果缺失或多余")
    meta = capture_manifest(fit, probe, folder, commit)
    guard.write_record(folder/"capture.json", meta)
    print("sealed capture", meta["count"], sha256(folder/"capture.json"), flush=True)


def coordinate(fit, probe, folder, commit, phase):
    if phase == "trial":
        sealed(fit)
        require(folder == fit.parent/TRIAL_DIR and (probe/"frozen.json").is_file()
                and shutil.disk_usage(fit).free > 21*2**30, "预演时机或空间不符")
        clear()
        folder.mkdir(mode=0o700, exist_ok=False)
        both(folder, phase)
        results = [read(folder/f"result{card}.json") for card in (0, 1)]
        validate(results, commit)
        sealed(fit)
        require(commit == source(), "预演版本变化")
        guard.write_record(folder/"ready.json", results)
        print("synthetic complete", sha256(folder/"ready.json"), flush=True)
        return
    if phase == "joint":
        sealed(fit)
        group, _ = models.registration(fit, TRAIN, "confirm")
        check_models(fit, TRAIN, group)
        trial = read(fit.parent/TRIAL_DIR/"ready.json")
        plan = joint(fit, probe, commit, time.time_ns(), trial, parameters=True)
        folder.mkdir(mode=0o700, exist_ok=False)
        guard.write_record(folder/"joint.json", plan)
        print("joint freeze", plan["count"], sha256(folder/"joint.json"), flush=True)
        return
    safe(folder, 0o700)
    if phase == "capture":
        once(fit, probe, folder, commit)
        return
    require(phase == "score" and not any((folder/k).exists() for k in ("scoring", "scores", "seal.json")),
            "禁止重复计分")
    safe(fit.parent/"data/W.pt", 0)
    meta = verify_capture(fit, probe, folder, commit)
    verify_joint(fit, probe, folder, commit, parameters=True)
    jobs, _ = models.registration(fit, TRAIN, "confirm")
    for job in jobs:
        score(folder, probe, job, meta)
    safe(fit.parent/"data/W.pt", 0)
    require(commit == source(), "计分中程序变化")
    guard.write_record(folder/"seal.json", finish(fit, probe, folder, commit))
    print("sealed scores", len(jobs), sha256(folder/"seal.json"), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("trial", "joint", "capture", "score"))
    cli.add_argument("--card", type=int, choices=(0, 1))
    args = cli.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    guard.thread_counts()
    commit = source()
    fixed_sources(commit)
    base = guard.personal_dir()/NEW
    fit, probe, folder = base/"fit", base/"probes", base/"evaluation"
    if args.phase == "trial":
        folder = base/TRIAL_DIR
    storage(fit)
    safe(probe, 0o700)
    require(not any_pause(fit) and not (probe/"failed").exists() and not (folder/"failed").exists(),
            "有暂停或故障")
    review_code(probe, commit)
    if args.card is not None:
        require(args.phase in ("capture", "trial"), "GPU 子进程只允许前向")
        safe(folder, 0o700)
        try:
            worker(fit, probe, folder, commit, args.card, trial=args.phase == "trial")
        except BaseException:
            (folder/"failed").touch()
            raise
        return
    require(not os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_initialized(),
            "协调器不得占卡")
    with (fit/"control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        coordinate(fit, probe, folder, commit, args.phase)


if __name__ == "__main__":
    main()
