"""04o 模型全部冻结后，锁定系数和对照，再单独复核 W。"""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import scipy
import torch

import direct_guard as guard
from direct_export import read
from gin_dose_budget import configure
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash
from gin_train_barrier import barrier, together
from gnn2snn.teachers.state import sha256
from if_scale_guard import any_pause, check_device, pressure
import readout_audit as audit
from readout_data import NEW, development, safe, sealed
from readout_edges import FLAGS, SOURCE, compile_library, library
from readout_model import LOCK, PLANS, waves
from readout_probe import HISTORIC, TRAIN, prepare_job, tasks
from readout_probe_audit import APPROVAL, approved, freeze, validate_plan
from readout_trial import memory, tested, trial_lane, validate_tests
from run_readout_train import check_models, clear, source, storage


def fixed_sources(commit):
    subprocess.run(["git", "merge-base", "--is-ancestor", TRAIN, commit], check=True)
    subprocess.run(["git", "diff", "--quiet", "--no-renames", "--diff-filter=MDT", TRAIN,
                    commit, "--", "src", "scripts", "configs", "requirements", "tasks",
                    "results"], check=True)
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1", "确定性环境不符")
    require(not any(Path("scripts").glob("readout_*.so")), "库须独立存放")


def health(output, card, job, number):
    require(not (output/"failed").exists(), "探针异常")
    reason, checks = pressure(card, [], 1.)
    guard.write_record(output/"pressure"/f"{job.key}-{number}.json", dict(
        card=card, key=job.key, reason=reason, checks=checks))
    require(not reason, "同卡压力或查询异常")


def lane(index, card, fit, output, gate, run, group, reg):
    with together(gate):
        check_device(card)
        device = configure(card, index)
        data = development(fit, reg)
        lib = library(output/"edges.so")
        gate.wait()
        for wave in waves(group, card):
            job = wave[index]
            counter = 0

            def check():
                nonlocal counter
                health(output, card, job, counter)
                counter += 1

            prepare_job(fit, output, job, reg, card, device, data, lib, check, run["commit"])
            torch.cuda.empty_cache()
            gate.wait()


def worker(fit, output, commit, phase, card):
    check_device(card)
    guard.write_record(output/f"{phase}{card}.json", dict(card=card, commit=commit, ns=time.time_ns()))
    if phase == "trial":
        torch.multiprocessing.spawn(trial_lane, nprocs=4, args=(card, output, barrier(4)))
        guard.write_record(output/f"tested{card}.json", tested(output, card, commit))
        return
    run = read(output/"registration.json")
    require(sha256(output/"edges.so") == run["library"] and sha256(SOURCE) == run["code"],
            "同拍归约库不一致")
    group = validate_plan(fit, run, commit)
    _, reg = audit.registration(fit, TRAIN, "confirm")
    torch.multiprocessing.spawn(lane, nprocs=4, args=(
        card, fit, output, barrier(4), run, group, reg))


def pair(phase, output):
    processes = []
    try:
        for card in (0, 1):
            processes.append(subprocess.Popen(["lab-run", str(card), sys.executable, "-B", "-u",
                                               __file__, phase, "--card", str(card)]))
    finally:
        codes = [p.wait() for p in processes]
    require(codes == [0, 0] and not (output/"failed").exists(), f"探针中断 {codes}")


def coordinate(fit, output, commit, phase):
    clear()
    sealed(fit)
    if phase == "trial":
        available = memory()
        require(available >= 80*2**30, "合成双卡八路演练主机内存不足")
        output.mkdir(mode=0o700, exist_ok=False)
        compile_library(output/"edges.so")
        pair(phase, output)
        tests = [read(output/f"tested{card}.json") for card in (0, 1)]
        rss = validate_tests(tests, commit, available)
        sealed(fit)
        require(commit == source(), "预演中版本变化")
        guard.write_record(output/"ready.json", dict(commit=commit, tests=tests, available=available, peak_sum=rss,
                           compiled=sha256(output/"edges.so"), code=sha256(SOURCE),
                           done_ns=time.time_ns()))
        print("GPU verification", len(tests), "host bytes", rss, "available", available, flush=True)
        return
    safe(output, 0o700)
    ready = read(output/"ready.json")
    require(not (output/"registration.json").exists() and ready["commit"] == commit
            and ready["tests"] == [read(output/f"tested{card}.json") for card in (0, 1)]
            and ready["tests"] == [tested(output, card, commit) for card in (0, 1)]
            and ready["peak_sum"] == validate_tests(ready["tests"], commit, ready["available"])
            and ready["compiled"] == sha256(output/"edges.so")
            and ready["code"] == sha256(SOURCE), "错过或重复原机预演")
    approved(fit)
    frozen = audit.verified(fit, TRAIN)
    confirmed, _ = audit.registration(fit, TRAIN, "confirm")
    check_models(fit, TRAIN, confirmed)
    reg = dict(commit=commit, train=TRAIN, lock=LOCK, plans=PLANS, approval=lf(APPROVAL),
               historic=HISTORIC, frozen=content_hash(frozen), start_ns=time.time_ns(),
               jobs=[j.key for j in tasks(confirmed)], library=ready["compiled"], code=ready["code"],
               flags=FLAGS, numpy=np.__version__, scipy=scipy.__version__, trial=content_hash(ready))
    validate_plan(fit, reg, commit)
    clear()
    require(memory() >= max(80*2**30, ready["peak_sum"]), "当前主机内存不足")
    guard.write_record(output/"registration.json", reg)
    pair(phase, output)
    require(commit == source() and sha256(output/"edges.so") == reg["library"], "版本变化")
    sealed(fit)
    final = freeze(fit, output, commit, models=True)
    guard.write_record(output/"frozen.json", dict(final, frozen_ns=time.time_ns()))
    print("sealed probes", final["count"], sha256(output/"frozen.json"), flush=True)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("trial", "fit"))
    cli.add_argument("--card", type=int, choices=(0, 1))
    args = cli.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    guard.thread_counts()
    commit = source()
    fixed_sources(commit)
    base = guard.personal_dir()/NEW
    fit, output = base/"fit", base/"probes"
    storage(fit)
    sealed(fit)
    require((fit/"frozen.json").is_file() and not any_pause(fit) and not (output/"failed").exists(),
            "训练未完成、有暂停或故障")
    if args.card is not None:
        safe(output, 0o700)
        try:
            worker(fit, output, commit, args.phase, args.card)
        except BaseException:
            (output/"failed").touch()
            raise
        return
    require(not os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_initialized(),
            "协调器不得占卡")
    with (fit/"control.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_NB | fcntl.LOCK_EX)
        coordinate(fit, output, commit, args.phase)


if __name__ == "__main__":
    main()
