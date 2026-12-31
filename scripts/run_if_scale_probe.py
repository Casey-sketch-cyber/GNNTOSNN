"""04n 原机入口。合成检查不读取真实输入，实测只允许一次。"""
import argparse
from collections import defaultdict
from dataclasses import asdict
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

import direct_guard as guard
from batch_packed import synthetic
from direct_export import read
from gin_dose_budget import configure
from gin_inputs import packed
from gin_noise import require
from gin_study import content_hash
from gnn2snn.teachers.state import revision, seed_all, sha256, versions
from if_scale_data import (FAMILIES, LOCK, NEW, OLD_SHA, PLAN, PLAN_SHA, SEEDS,
                           Probe, batches, construct, fit_set, prepare, previous)
from if_scale_probe import deterministic_train, divisors, measure, probe, snapshot, warm
from if_scale_rule import aggregate, means

REMOTE = "refs/remotes/origin/codex/if-output-scale"


def source():
    guard.check_sources()
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("gin_", "if_scale", "batch_packed")):
            require(Path(module.__file__).resolve().parent == Path.cwd()/"scripts", "导入来源不符")
    commit = revision()
    require(subprocess.check_output(["git", "rev-parse", REMOTE], text=True).strip() == commit
            and sha256(PLAN) == PLAN_SHA, "代码或任务书不符")
    subprocess.run(["git", "merge-base", "--is-ancestor", LOCK, commit], check=True)
    subprocess.run(["git", "diff", "--quiet", "--no-renames", "--diff-filter=MDT", LOCK, "--",
                    "src", "scripts", "configs", "requirements", "tasks", "results"], check=True)
    previous()
    subprocess.run(["lab-check", "--quiet"], check=True)
    return commit


def smoke(device):
    fake = packed(synthetic(384, 1000))
    idx = torch.arange(384).reshape(3, 128)
    batch = fake(idx[-1]).to(device)
    results = []
    for f in FAMILIES:
        for side in ("a", "s"):
            seed_all(SEEDS[0])
            job = Probe(f, side, SEEDS[0])
            model = construct(job).to(device)
            with deterministic_train(device):
                base = snapshot(model)
                for d in divisors(job):
                    a = measure(model, job, base, batch, d)
                    require(a == measure(model, job, base, batch, d), "合成前后向重复不一致")
                    results.append(content_hash(a))
                _, curve = warm(model, job.config(), fake, idx[:2], device, 1., False)
                results.append(content_hash(curve))
    return results


def jobs(card):
    return [Probe(f, side, s) for s in SEEDS[card::2] for f in FAMILIES for side in ("a", "s")]


def filename(job):
    return f"{job.family}-{job.kind}-{job.seed}.json"


def per_card(root, card, commit, phase):
    require(guard.check_card()["card"] == card and read(root/(phase+".json"))["commit"] == commit,
            "设备或代码不符")
    guard.write_record(root/f"{phase}{card}.json", dict(commit=commit, start_ns=time.time_ns()))
    device = configure(card, 0)
    if phase == "smoke":
        guard.write_record(root/f"passed{card}.json", dict(commit=commit, checks=smoke(device)))
        return
    reg = read(root/"registration.json")
    require(reg["commit"] == commit and reg["plan"] == PLAN_SHA, "登记不符")
    train = fit_set(root, reg["data"])
    ids = batches()
    for job in jobs(card):
        require(guard.check_card()["card"] == card and not (root/"failed").exists()
                and (root/"data/U.pt").stat().st_mode & 0o777 == 0, "设备变化、解封或中止")
        start = time.time_ns()
        obj = probe(job, train, ids, device)
        means(job, obj)
        guard.write_record(root/"probe"/filename(job), dict(
            job=asdict(job), config=asdict(job.config()), card=card, registration=content_hash(reg),
            start_ns=start, end_ns=time.time_ns(), **obj))
        print("measured", filename(job), flush=True)


def summarize(root, reg):
    grouped, hashes, initial, trajectories = defaultdict(dict), {}, {}, {}
    for card in (0, 1):
        for job in jobs(card):
            path = root/"probe"/filename(job)
            rec = read(path)
            require(rec["registration"] == content_hash(reg) and rec["job"] == asdict(job)
                    and rec["config"] == asdict(job.config()) and rec["card"] == card, "测量身份不符")
            pair = f"{job.family}-{job.seed}"
            require(initial.setdefault(pair, rec["init"]) == rec["init"], "普通和脉冲起点不符")
            for (stage, d), values in means(job, rec).items():
                grouped[job.family, job.kind, stage, d][job.seed] = values
            hashes[path.name] = sha256(path)
            if job.steps:
                trajectories[pair] = {d: [c[i-1] for i in (1, 32, 128)]
                                      for d, c in rec["warm"].items()}
    require(set(hashes) == {p.name for p in (root/"probe").iterdir()}, "多余探针记录")
    return dict(registration=content_hash(reg), files=hashes, initial=initial, warm_1_32_128=trajectories,
                **aggregate(grouped))


def coordinator(root, commit, phase):
    require(all(not guard.gpu_pids(c) for c in (0, 1)), "探针需要空闲卡")
    if phase == "smoke":
        for path in (root.parent.parent, root.parent):
            path.mkdir(mode=0o700, exist_ok=True)
            require(path.resolve(strict=True) == path and path.stat().st_uid == os.getuid()
                    and path.stat().st_mode & 0o777 == 0o700, "合成检查目录不符")
        root.mkdir(mode=0o700, exist_ok=False)
    else:
        smoke_root = smoke_dir(root.parent, commit)
        require(smoke_root.resolve(strict=True) == smoke_root
                and not (smoke_root/"failed").exists(), "合成检查异常")
        for c in (0, 1):
            check = read(smoke_root/f"passed{c}.json")
            expected = sum(1+len(divisors(j)) for j in jobs(c)[:4])
            require(check["commit"] == commit and len(check["checks"]) == expected, "合成检查未完成")
        root.mkdir(mode=0o700, exist_ok=False)
        reg = dict(commit=commit, plan=PLAN_SHA, lock=LOCK, previous=OLD_SHA,
                   versions=versions(), start_ns=time.time_ns(), data=prepare(root))
        guard.write_record(root/"registration.json", reg)
    guard.write_record(root/(phase+".json"), dict(commit=commit, start_ns=time.time_ns()))
    children = []
    try:
        for card in (0, 1):
            children.append(subprocess.Popen(["lab-run", str(card), sys.executable, "-B", "-u",
                                              __file__, phase, "--card", str(card)]))
    finally:
        codes = [p.wait() for p in children]
    require(codes == [0, 0] and source() == commit and not (root/"failed").exists(),
            f"{phase} 失败 {codes}")
    if phase == "probe":
        require((root/"data/U.pt").stat().st_mode & 0o777 == 0, "留出已开启")
        result = summarize(root, reg)
        guard.write_record(root/"probe-summary.json", result)
        print("probe", sha256(root/"probe-summary.json"), result["decision"], flush=True)


def smoke_dir(base, commit):
    return base/(NEW+"-work")/"checks"/("smoke-"+commit)


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("phase", choices=("smoke", "probe"))
    cli.add_argument("--card", type=int, choices=(0, 1))
    args = cli.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    guard.thread_counts()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1", "进程启动环境不符")
    if args.card is None:
        require(not os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_initialized(),
                "协调器不得使用 CUDA")
    commit = source()
    base = guard.personal_dir()
    root = smoke_dir(base, commit) if args.phase == "smoke" else base/NEW
    require(root.resolve() == root and shutil.disk_usage(base).free > 12*2**30, "目录或空间不符")
    if root.exists():
        require(root.stat().st_mode & 0o777 == 0o700 and root.stat().st_uid == os.getuid(),
                "个人目录权限不符")
    if args.card is None:
        coordinator(root, commit, args.phase)
    else:
        try:
            per_card(root, args.card, commit, args.phase)
        except BaseException:
            (root/"failed").touch()
            raise


if __name__ == "__main__":
    main()
