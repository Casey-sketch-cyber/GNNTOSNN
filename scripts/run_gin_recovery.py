"""04j 事故后一次续接和一次留出。始终锁原控制锁，绝不重启原训练入口。"""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import torch

import direct_guard as guard
import gin_dose_audit as audit
from direct_export import read
from gin_dose import confirm_jobs, for_card
from gin_dose_budget import configure
from gin_dose_data import checked, development, unlock
from gin_dose_train import holdout, replay
from gin_fair import EVIDENCE
from gin_noise import require
from gin_recovery import JOBS, LANES, LOCK, ORIGINAL, OUTPUT, binding, incident, witness
from gin_recovery_files import own, snapshot, stage, verify_copies
from gin_recovery_train import prepare, resume
from gin_study import content_hash
from gin_train_barrier import barrier, together
from gnn2snn.teachers.state import revision, sha256, versions
from run_gin_dose import OUT, REMOTE, check_models, check_storage


def source(commit):
    guard.check_sources()
    for name, module in tuple(sys.modules.items()):
        if name.startswith(("gin_", "batch_packed", "collect_gin_", "run_gin_")):
            require(Path(module.__file__).resolve().parent == Path.cwd()/"scripts", "导入位置不符")
    require(subprocess.check_output(["git", "rev-parse", REMOTE], text=True).strip() ==
            commit == revision() and versions() == read(EVIDENCE)["versions"], "部署来源不符")
    witness()
    subprocess.run(["git", "merge-base", "--is-ancestor", LOCK, commit], check=True)
    subprocess.run(["git", "diff", "--quiet", LOCK, "--", "src", "configs", "tasks", "results",
                    "scripts", ":(exclude)scripts/gin_dose_audit.py",
                    ":(exclude)scripts/*gin_recovery*.py", ":(exclude)scripts/gin_train_barrier.py"],
                   check=True)
    subprocess.run(["git", "diff", "--quiet", "--diff-filter=MDT", ORIGINAL, "--", "src", "configs",
                    "tasks", "results", "scripts", ":(exclude)scripts/gin_dose_audit.py"], check=True)


def idle():
    require(all(not guard.gpu_pids(i) for i in (0, 1)), "设备未空闲")


def unlocked_root(root):
    require(root.resolve(strict=True) == root and root.stat().st_uid == os.getuid()
            and not (root/"failed").exists(), "恢复目录异常")


def check_card(card):
    require(guard.check_card()["card"] == card, "物理卡变化")


def authorize(rank, gate, root, commit):
    """每个进程先检查自己的完整状态。唯一的事故回执须在第一步更新前落盘。"""
    gate.wait()
    if rank == 0:
        guard.write_record(root/"incident.json", incident(commit, time.time_ns()))
    gate.wait()
    binding(root, commit)
    return read(root/"incident.json")


def lane(rank, gate, old, root, reg, commit):
    with together(gate):
        device = configure(0, LANES[rank])
        check_card(0)
        datasets = development(old/"data", reg["data"])
        job = JOBS[rank]
        bundle = prepare(job, root, reg, device, datasets, witness())
        check_card(0)
        stamp = authorize(rank, gate, root, commit)
        require(not (root/"failed").exists() and not (root/"frozen.json").exists()
                and (old/"data/H.pt").stat().st_mode & 0o777 == 0, "续接已被阻断")
        resume(job, root, reg, device, bundle, stamp)
        replay(root, job, reg, device, 0, datasets)
        check_card(0)


def card_run(old, root, commit, phase, index, frozen_hash):
    check_card(index)
    require(not guard.gpu_pids(os.environ["CUDA_VISIBLE_DEVICES"]), "设备占用")
    require(read(root/"control"/(phase+".json"))["commit"] == commit,
            "入口未由本次协调器登记")
    guard.write_record(root/"control"/f"{phase}{index}.json",
                       dict(commit=commit, card=index, phase=phase, start_ns=time.time_ns()))
    reg = audit.registration(root, ORIGINAL)
    require(reg == audit.registration(old, ORIGINAL), "起训来源不符")
    if phase == "resume":
        require(index == 0 and not frozen_hash and not (root/"incident.json").exists()
                and not (root/"frozen.json").exists(), "仅限原三份及原卡")
        torch.multiprocessing.spawn(lane, args=(barrier(3), old, root, reg, commit), nprocs=3)
        return
    binding(root, commit)
    frozen = audit.verify_frozen(root, ORIGINAL)
    require(sha256(root/"frozen.json") == frozen_hash and
            read(root/"control/opened.json")["frozen"] == content_hash(frozen), "留出未开启")
    items = checked(old/"data/H.pt", reg["data"]["splits"]["H"])
    device = configure(index, 0)
    for job in for_card(confirm_jobs(read(root/"panel.json")["chosen"]), index):
        unlocked_root(root)
        check_card(index)
        holdout(root, job, reg, device, index, items, content_hash(frozen))
        print("H 已登记", job.key, flush=True)


def workers(root, phase, commit, frozen_hash):
    source(commit)
    idle()
    guard.write_record(root/"control"/(phase+".json"), dict(commit=commit, start_ns=time.time_ns()))
    tasks = []
    for i in ([0] if phase == "resume" else [0, 1]):
        cmd = ["lab-run", str(i), sys.executable, "-B", "-u", __file__, phase, "--index", str(i),
               "--commit", commit]
        if frozen_hash:
            cmd.extend(["--frozen", frozen_hash])
        tasks.append(subprocess.Popen(cmd))
    codes = [p.wait() for p in tasks]
    require(not any(codes) and not (root/"failed").exists(), "设备进程中断")
    source(commit)


def coordinate(old, root, phase, commit, frozen_hash):
    import fcntl
    with own(old/"control.lock").open("r+b") as fd:
        fcntl.flock(fd, fcntl.LOCK_NB | fcntl.LOCK_EX)
        check_storage(guard.personal_dir(), old)
        idle()
        if phase == "resume":
            require(not frozen_hash, "不能续接已冻结状态")
            root.mkdir(mode=0o700, exist_ok=False)
        else:
            unlocked_root(root)
            require(frozen_hash and sha256(own(root/"frozen.json")) == frozen_hash and
                    not any((root/name).exists() for name in
                            ("opened", "holdout", "seal.json", "control/opened.json")), "H 已开始或入口错误")
        try:
            if phase == "resume":
                _, files = snapshot(old)
                stage(old, root, files)
                workers(root, phase, commit, frozen_hash)
                verify_copies(old, root, commit)
                check_models(root, ORIGINAL)
                frozen = audit.freeze(root, ORIGINAL)
                guard.write_record(root/"frozen.json", dict(frozen, frozen_ns=time.time_ns()))
                audit.verify_frozen(root, ORIGINAL)
                print("训练和 V 复核封存", sha256(root/"frozen.json"), flush=True)
                return
            reg = verify_copies(old, root, commit)
            check_models(root, ORIGINAL)
            frozen = audit.verify_frozen(root, ORIGINAL)
            idle()
            mark = dict(frozen=content_hash(frozen), start_ns=time.time_ns(), commit=commit)
            guard.write_record(root/"control/opened.json", mark)
            unlock(old/"data", reg["data"], mark["frozen"], content_hash(read(root/"frozen.json")))
            workers(root, phase, commit, frozen_hash)
            verify_copies(old, root, commit, opened=True)
            check_models(root, ORIGINAL)
            guard.write_record(root/"seal.json", audit.finish(root, ORIGINAL))
            print("全部封存", sha256(root/"seal.json"), flush=True)
        except BaseException:
            (root/"failed").touch(exist_ok=True)
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["resume", "assess"])
    parser.add_argument("--commit", required=True)
    parser.add_argument("--index", type=int, choices=[0, 1])
    parser.add_argument("--frozen")
    args = parser.parse_args()
    os.umask(0o077)
    torch.set_num_threads(1)
    guard.thread_counts()
    require(os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8"
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1", "运行环境错误")
    source(args.commit)
    base = guard.personal_dir()
    old, root = base/OUT, base/OUTPUT
    check_storage(base, old)
    if args.index is None:
        require(not os.environ.get("CUDA_VISIBLE_DEVICES") and not torch.cuda.is_initialized(),
                "协调器不能使用显卡")
        coordinate(old, root, args.phase, args.commit, args.frozen)
    else:
        unlocked_root(root)
        try:
            card_run(old, root, args.commit, args.phase, args.index, args.frozen)
        except BaseException:
            (root/"failed").touch(exist_ok=True)
            raise


if __name__ == "__main__":
    try:
        main()
    except BaseException as exc:
        # 仅记异常类型和位置，避免调度器、轮数或确认成绩进入盲态控制日志。
        sites = [(Path(t.filename).name, t.lineno) for t in traceback.extract_tb(exc.__traceback__)]
        print("停核", type(exc).__name__, sites, flush=True)
        sys.exit(1)
