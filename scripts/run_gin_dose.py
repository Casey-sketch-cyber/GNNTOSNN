"""04j 单次批处理。预检、训练封存、开 H 三个入口分开，禁止自动重试。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

import direct_guard as guard
import gin_dose_audit as audit
from direct_export import read
from gin_dose import (LOCK, PLAN, PLAN_SHA, base_jobs, confirm_jobs, for_card, screen_jobs)
from gin_dose_budget import configure, profile
from gin_dose_data import checked, development, prepare, unlock
from gin_dose_train import holdout, learn, replay
from gin_fair import EVIDENCE
from gin_learn import check_checkpoint, folders, read_row
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash
from gnn2snn.teachers.state import revision, sha256, versions

OUT = "gnntosnn-04j-dose"
REMOTE = "refs/remotes/origin/codex/gin-dose"
PHASES = ("profile", "base", "screen", "confirm", "holdout")


def source():
    guard.check_sources()
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("gin_", "batch_packed", "collect_gin_")):
            require(Path(module.__file__).resolve().parent == Path.cwd()/"scripts", "导入来源不符")
    commit = revision()
    require(subprocess.check_output(["git", "rev-parse", REMOTE], text=True).strip() == commit
            and lf(PLAN) == PLAN_SHA and versions() == read(EVIDENCE)["versions"],
            "副本、任务或环境版本不符")
    subprocess.run(["git", "merge-base", "--is-ancestor", LOCK, commit], check=True)
    subprocess.run(["git", "diff", "--quiet", LOCK, "--", "src", "configs", "tasks",
                    "results", "scripts", ":(exclude)scripts/*gin_dose*.py"], check=True)
    return commit


def phase_jobs(root, commit, phase):
    if phase == "base":
        return base_jobs()
    if phase == "screen":
        selection = audit.after_base(root, commit)
        require(read(root/"base.json") == selection, "基础筛选未锁定")
        return screen_jobs(selection["gcn"])
    require(phase in ("confirm", "holdout"), "阶段不支持")
    panel = audit.after_screen(root, commit)
    require(read(root/"panel.json") == panel, "确认项未锁定")
    return confirm_jobs(panel["chosen"])


def check_storage(base, root):
    subprocess.run(["lab-check", "--quiet"], check=True)
    require(root.resolve(strict=True) == base/OUT and root.stat().st_uid == os.getuid()
            and shutil.disk_usage(base).free > 12*2**30, "输出路径、挂载或剩余空间不符")


def train_lane(lane, card, jobs, root, reg, width):
    device = configure(card, lane)
    require(guard.check_card()["card"] == card, "可见设备不符")
    pair = development(root/"data", reg["data"])
    for job in jobs[lane::width]:
        require(not (root/"failed").exists() and not (root/"frozen.json").exists()
                and (root/"data/H.pt").stat().st_mode & 0o777 == 0, "训练已暂停或结束")
        require(guard.check_card()["card"] == card, "卡号变化")
        learn(job, root, reg, device, card, pair)
        if job.stage == "confirm":
            replay(root, job, reg, device, card, pair)
        torch.cuda.empty_cache()


def at_card(root, commit, phase, card):
    require(guard.check_card()["card"] == card, "物理卡选择错误")
    require(not guard.gpu_pids(os.environ["CUDA_VISIBLE_DEVICES"]), "卡上存在其他进程")
    marker = root/"control"/f"{phase}{card}.json"
    require(read(root/"control"/(phase+".json"))["commit"] == commit, "未由本轮协调器开启")
    guard.write_record(marker, dict(card=card, commit=commit, phase=phase, start_ns=time.time_ns()))
    if phase == "profile":
        measured = profile(card)
        guard.write_record(root/f"profile{card}.json",
                           dict(commit=commit, card=card, measured=measured))
        return
    reg = audit.registration(root, commit)
    jobs = for_card(phase_jobs(root, commit, phase), card)
    if phase == "holdout":
        frozen = audit.verify_frozen(root, commit)
        require(read(root/"control"/"opened.json")["frozen"] == content_hash(frozen),
                "H 不允许开启")
        items = checked(root/"data/H.pt", reg["data"]["splits"]["H"])
        device = configure(card, 0)
        for job in jobs:
            require(not (root/"failed").exists() and guard.check_card()["card"] == card,
                    "留出已暂停或卡号变化")
            holdout(root, job, reg, device, card, items, content_hash(frozen))
            print("H 已登记", job.key, flush=True)
        return
    for code, config in audit.budget(root, commit)["cards"][str(card)].items():
        group = [j for j in jobs if code == j.family+("-s" if j.steps else "-a")]
        if not group:
            continue
        n = min(len(group), config["lanes"])
        torch.multiprocessing.spawn(train_lane, args=(card, group, root, reg, n), nprocs=n)


def run_pair(root, commit, phase):
    require(source() == commit, "源码变化")
    check_storage(guard.personal_dir(), root)
    require(not (root/"failed").exists() and all(not guard.gpu_pids(i) for i in (0, 1)),
            "有失败记录或外部 GPU 占用")
    guard.write_record(root/"control"/(phase+".json"), dict(commit=commit, start_ns=time.time_ns()))
    children = []
    for card in (0, 1):
        args = ["lab-run", str(card), sys.executable, "-B", "-u", __file__, "card",
                "--phase", phase, "--index", str(card)]
        children.append(subprocess.Popen(args))
    codes = [p.wait() for p in children]
    require(codes == [0, 0] and not (root/"failed").exists(), f"{phase} 中断 {codes}")
    require(source() == commit, "源码变化")


def check_models(root, commit):
    selection = audit.after_screen(root, commit)["chosen"]
    for job in base_jobs()+screen_jobs(selection["gcn"])+confirm_jobs(selection):
        row = read_row(root, job, commit)
        folder, _ = folders(root, job)
        require(folder.resolve(strict=True) == folder and sha256(folder/"last.pt") == row["last_sha256"],
                "断点路径或指纹变化")
        check_checkpoint(folder, row)


def coordinate(mode, base, root, commit):
    import fcntl
    with (root/"control.lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_NB | fcntl.LOCK_EX)
        check_storage(base, root)
        require(not (root/"failed").exists(), "存在失败记录，须先复议")
        if mode == "profile":
            run_pair(root, commit, "profile")
            budget = audit.budget(root, commit)
            guard.write_record(root/"budget.json", budget)
            print("合成预估", budget, flush=True)
            return
        if mode == "train":
            b = audit.budget(root, commit)
            require(read(root/"budget.json") == b and b["feasible"], "合成预算未通过")
            require(not (root/"registration.json").exists() and not (root/"data").exists(),
                    "已开始，不能重开")
            start = time.time_ns()
            data = prepare(base, root/"data")
            reg = dict(commit=commit, plan=PLAN_SHA, plan_commit=LOCK, budget=content_hash(b),
                       start_ns=start, data=data, versions=versions())
            guard.write_record(root/"registration.json", reg)
            run_pair(root, commit, "base")
            guard.write_record(root/"base.json", audit.after_base(root, commit))
            run_pair(root, commit, "screen")
            guard.write_record(root/"panel.json", audit.after_screen(root, commit))
            run_pair(root, commit, "confirm")
            check_models(root, commit)
            frozen = audit.freeze(root, commit)
            guard.write_record(root/"frozen.json", dict(frozen, frozen_ns=time.time_ns()))
            print("训练和 V 复核封存", sha256(root/"frozen.json"), flush=True)
            return
        require(mode == "assess" and not (root/"opened").exists() and not (root/"holdout").exists()
                and not (root/"seal.json").exists(), "H 已开始或入口不符")
        check_models(root, commit)
        frozen = audit.verify_frozen(root, commit)
        require(all(not guard.gpu_pids(i) for i in (0, 1)), "开 H 前有外部 GPU 占用")
        mark = dict(frozen=content_hash(frozen), start_ns=time.time_ns(), commit=commit)
        guard.write_record(root/"control"/"opened.json", mark)
        reg = audit.registration(root, commit)
        unlock(root/"data", reg["data"], mark["frozen"], content_hash(read(root/"frozen.json")))
        run_pair(root, commit, "holdout")
        check_models(root, commit)
        guard.write_record(root/"seal.json", audit.finish(root, commit))
        print("全部封存", sha256(root/"seal.json"), flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("profile", "train", "assess", "card"))
    p.add_argument("--index", type=int, choices=(0, 1))
    p.add_argument("--phase", choices=PHASES)
    args = p.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    guard.thread_counts()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1", "进程启动环境不符")
    base, commit = guard.personal_dir(), source()
    root = base/OUT
    if args.mode == "profile":
        root.mkdir(mode=0o700, exist_ok=False)
    check_storage(base, root)
    if args.mode == "card":
        try:
            require(args.phase and args.index is not None, "物理卡或阶段缺失")
            at_card(root, commit, args.phase, args.index)
        except BaseException:
            (root/"failed").touch(exist_ok=True)
            raise
    else:
        require(not os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_initialized(),
                "协调器须禁用 CUDA")
        coordinate(args.mode, base, root, commit)


if __name__ == "__main__":
    main()
