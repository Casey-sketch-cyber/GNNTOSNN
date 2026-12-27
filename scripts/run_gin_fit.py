"""04k 独立工作目录。先完成 04j，再预检时间，训练复核冻结后才开启新模型的 H。"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import torch

import direct_guard as guard
import gin_fit_audit as audit
from direct_export import read
from gin_dose import for_card
from gin_dose_budget import configure
from gin_dose_data import checked, development, prepare, unlock
from gin_dose_train import holdout, learn, replay
from gin_fair import EVIDENCE
from gin_fit import LOCK, NEW, OLD, PLAN, PLAN_SHA, build, check_initial, jobs
from gin_fit_budget import WIDTH, enough, estimate, plans, profile
from gin_learn import check_checkpoint, folders, read_row
from gin_fit import RECOVERY
from gin_noise import require
from gin_train_barrier import barrier, together
from gin_noise_sources import lf
from gin_study import content_hash
from gnn2snn.teachers.state import revision, sha256, versions

REMOTE = "refs/remotes/origin/codex/gin-spike-fit"
PHASES = ("profile", "train", "holdout")


def source():
    guard.check_sources()
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("gin_", "batch_packed", "collect_gin_")):
            require(Path(module.__file__).resolve().parent == Path.cwd()/"scripts", "导入来源不符")
    commit = revision()
    require(subprocess.check_output(["git", "rev-parse", REMOTE], text=True).strip() == commit
            and lf(PLAN) == PLAN_SHA and versions() == read(EVIDENCE)["versions"],
            "副本、锁稿或环境版本不符")
    # 旧实施、原方案和上游新实施均须在源树中。只承接续接绑定和同卡退场改动。
    original = "040217e6859c4ade6672bdc3d52e33abfb34e637"
    for ancestor in (LOCK, original, RECOVERY):
        subprocess.run(["git", "merge-base", "--is-ancestor", ancestor, commit], check=True)
    allowed = ("gin_fit.py", "gin_fit_audit.py", "run_gin_fit.py", "gin_dose_audit.py")
    subprocess.run(["git", "diff", "--quiet", "--diff-filter=MDT", original, "--", "src", "configs",
                    "tasks", "results", "scripts", *(":(exclude)scripts/"+x for x in allowed)],
                   check=True)
    upstream = ("gin_dose_audit.py", "gin_recovery.py", "gin_train_barrier.py")
    subprocess.run(["git", "diff", "--quiet", RECOVERY, "--", "tasks/04j-recovery.md",
                    "tasks/04j-interruption.json", *("scripts/"+x for x in upstream)], check=True)
    return commit


def storage(base, root):
    subprocess.run(["lab-check", "--quiet"], check=True)
    require(root.resolve(strict=True) == base/NEW and root.stat().st_uid == os.getuid()
            and (base/OLD).resolve(strict=True) == base/OLD
            and (base/OLD).stat().st_uid == os.getuid() and shutil.disk_usage(base).free > 12*2**30,
            "目录、挂载或剩余空间不符")


def lane_train(lane, card, pair, root, reg, gate):
    with together(gate):
        device = configure(card, lane)
        require(guard.check_card()["card"] == card, "卡号变化")
        tv = development(root/"data", reg["data"])
        for job in pair[lane]:
            require(not (root/"failed").exists() and not (root/"frozen.json").exists()
                    and (root/"data/H.pt").stat().st_mode & 0o777 == 0, "训练停止或 H 已打开")
            require(guard.check_card()["card"] == card, "物理卡改变")
            learn(job, root, reg, device, card, tv, builder=build)
            replay(root, job, reg, device, card, tv, builder=build)
            torch.cuda.empty_cache()


def paired_lanes(card):
    batches = list(plans(card))
    for i, (side, n) in enumerate(WIDTH.items()):
        left, right = batches[2*i:2*i+2]
        require(left[0] == right[0] == side and len(left[1]) == len(right[1]) == n,
                "预检和执行的并发度不一致")
        yield list(zip(left[1], right[1], strict=True))


def at_card(root, commit, phase, card):
    mark = root/"control"/(phase+str(card)+".json")
    require(not (root/"failed").exists() and guard.check_card()["card"] == card
            and read(root/"control"/(phase+".json"))["commit"] == commit
            and read(root/"origin.json")["commit"] == commit, "非本批物理卡或已中止")
    guard.write_record(mark, dict(card=card, commit=commit, phase=phase, start_ns=time.time_ns()))
    if phase == "profile":
        guard.write_record(root/f"profile{card}.json",
                           dict(commit=commit, card=card, measured=profile(card)))
        return
    reg = audit.registration(root, commit)
    if phase == "train":
        for pairs in paired_lanes(card):
            gate = barrier(len(pairs))
            torch.multiprocessing.spawn(lane_train, args=(card, pairs, root, reg, gate),
                                        nprocs=len(pairs))
        return
    require(phase == "holdout", "阶段不符")
    device = configure(card, 0)
    frozen = audit.verify_frozen(root, commit)
    fingerprint = content_hash(frozen)
    require(read(root/"control"/"opened.json")["frozen"] == fingerprint, "H 未按本次冻结开启")
    items = checked(root/"data/H.pt", reg["data"]["splits"]["H"])
    for j in for_card(jobs(), card):
        require(not (root/"failed").exists() and guard.check_card()["card"] == card, "停止 H")
        holdout(root, j, reg, device, card, items, fingerprint, builder=build)
        print("H 已登记", j.key, flush=True)


def run_pair(root, commit, phase):
    require(source() == commit and phase in PHASES, "源码或阶段变化")
    storage(guard.personal_dir(), root)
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
    for job in jobs():
        row = read_row(root, job, commit)
        folder, _ = folders(root, job)
        require(folder.resolve(strict=True) == folder and sha256(folder/"last.pt") == row["last_sha256"],
                "断点路径或指纹变化")
        check_checkpoint(folder, row)


def coordinate(mode, base, root, commit, previous_seal):
    import fcntl
    with (root/"control.lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_NB | fcntl.LOCK_EX)
        storage(base, root)
        require(not (root/"failed").exists(), "存在失败登记，先复核")
        prior = audit.bind(base/OLD)
        require(previous_seal == prior["seal"], "04j 封存回执有变")
        if mode == "profile":
            start = time.time_ns()
            require(prior["done_ns"] < start, "04j 未先封存")
            if not enough(estimate(prior["previous"]), start):
                print("时限不足，整批不启动", flush=True)
                return
            guard.write_record(root/"origin.json", dict(commit=commit, lock=LOCK, plan=PLAN_SHA,
                                                        start_ns=start, prior=prior))
            run_pair(root, commit, "profile")
            b = audit.budget(root, commit)
            guard.write_record(root/"budget.json", b)
            print("预检完毕", round(b["wall"], 4), "h", enough(b, time.time_ns()), flush=True)
            return
        require(read(root/"origin.json")["prior"] == prior, "04j 登记变化")
        if mode == "train":
            b = audit.budget(root, commit)
            require(b == read(root/"budget.json") and not (root/"registration.json").exists()
                    and not (root/"data").exists(), "预算变化或试图重复训练")
            initial = check_initial()
            start = time.time_ns()
            if not enough(b, start):
                print("时限不足，整批不启动", flush=True)
                return
            data = prepare(base, root/"data")
            audit.compare_data(data, prior["data"])
            reg = dict(commit=commit, plan=PLAN_SHA, plan_commit=LOCK, budget=content_hash(b),
                       start_ns=start, initial=initial, data=data, versions=versions())
            guard.write_record(root/"registration.json", reg)
            run_pair(root, commit, "train")
            check_models(root, commit)
            frozen = audit.freeze(root, commit)
            guard.write_record(root/"frozen.json", dict(frozen, frozen_ns=time.time_ns()))
            print("训练和 V 复核封存", sha256(root/"frozen.json"), flush=True)
            return
        require(mode == "assess" and not (root/"opened").exists() and not (root/"holdout").exists()
                and not (root/"seal.json").exists(), "H 已开始或阶段不符")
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
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("profile", "train", "assess", "card"))
    parser.add_argument("--previous-seal")
    parser.add_argument("--phase", choices=PHASES)
    parser.add_argument("--index", type=int, choices=(0, 1))
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    guard.thread_counts()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1", "进程启动环境不符")
    base, commit = guard.personal_dir(), source()
    root = base/NEW
    if args.mode == "profile":
        root.mkdir(mode=0o700, exist_ok=False)
    storage(base, root)
    if args.mode == "card":
        try:
            require(args.phase and args.index is not None, "缺少卡号或阶段")
            at_card(root, commit, args.phase, args.index)
        except BaseException:
            (root/"failed").touch(exist_ok=True)
            raise
    else:
        require(not os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_initialized()
                and args.previous_seal, "协调器需禁用 CUDA 并绑定 04j 回执")
        coordinate(args.mode, base, root, commit, args.previous_seal)


if __name__ == "__main__":
    main()
