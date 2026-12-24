"""独立的 04d 补项，原 04 矩阵、登记与凭据只读。"""
import argparse
import os
import subprocess
from dataclasses import replace
from pathlib import Path

import torch

import direct_guard as guard
from direct_export import read
from direct_formal import cases, preflight_versions
from direct_reference import correct, teacher
from gnn2snn.direct_train.records import check_files, check_report
from gnn2snn.teachers.state import revision, sha256
from gnn2snn.teachers.train import fit

TASK = Path("tasks/04d-codex-gin-extension.md")
BASE = "42eaf7f901847e85d5f952eaef3855ca089909ba"
NAME = "gnntosnn-04d-gin8"


def plan():
    (old,) = [c for c in cases() if c.key.as_posix() == "cifar10-sp/gin_plus/T4"]
    if old.seeds != (0, 1) or old.setting != dict(factor=1., threshold=1., kind="IF", steps=4):
        raise ValueError("原四步设置不匹配")
    return replace(old, setting=dict(old.setting, steps=8))


def source():
    guard.check_sources()
    head = revision()
    ref = "refs/remotes/origin/codex/gin-verify"
    if subprocess.check_output(["git", "rev-parse", ref], text=True).strip() != head:
        raise RuntimeError("与移交的已推送提交不符")
    subprocess.run(["git", "diff", "--exit-code", BASE, "HEAD", "--", "src/gnn2snn/teachers",
                    "src/gnn2snn/direct_train", "src/gnn2snn/config.py", "scripts/direct*.py",
                    "src/gnn2snn/graphs", "src/gnn2snn/stage0.py", "requirements",
                    "scripts/teachers.py", "scripts/timing.py",
                    "configs/direct", "configs/cifar10-sp"], check=True)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", str(TASK),
                    "results/stage0", "results/direct"], check=True)
    return head


def registration(base, commit, create=False):
    root, record = base / NAME, base / (NAME + ".register.json")
    meta = dict(commit=commit, name=NAME, protocol=sha256(TASK))
    if create:
        if record.exists():
            raise FileExistsError(record)
        root.mkdir(mode=0o700, exist_ok=False)
        guard.write_record(record, meta)
    if (record.is_symlink() or read(record) != meta or root.resolve(strict=True) != root
            or root.stat().st_uid != os.getuid() or not root.is_dir()):
        raise ValueError("04d 登记不符")
    return root


def coordinates(root, case, seed):
    key = case.raw(seed)
    return root / "full" / key, (root / "reports" / key).with_suffix(".json")


def resume_allowed(work, target):
    for file in (target, target.with_suffix(".test-started.tmp"),
                 target.with_suffix(".json.tmp"), work / "test-claim.json"):
        if file.exists() or file.is_symlink():
            raise FileExistsError(f"已有评测痕迹 {file}")
    if work.is_symlink() or (work.exists() and not (work / "checkpoint.pt").is_file()):
        raise RuntimeError("中断目录不完整")
    return work.exists()


def validate(row, case, seed, commit):
    check_report(row, case.path, case.cfg, seed, case.setting, tuning=False, commit=commit)
    correct(row["test_score"])
    _, refs = teacher(case)
    if (any(r["parameters"] != row["parameters"] or r["versions"] != row["versions"]
            or r["weights_sha256"] == row["weights_sha256"] for r in refs)):
        raise ValueError("与四份教师的参数量、版本或权重独立性不符")


def exclude_old(base, case):
    old = base / "gnntosnn-formal-8c32ffc63"
    for seed in case.seeds:
        work, target = coordinates(old, case, seed)
        if work.exists() or work.is_symlink() or any(target.parent.glob("T8.*")):
            raise FileExistsError("旧目录已有八步记录")
    if (Path("results/direct/trained") / case.key).exists():
        raise FileExistsError("原矩阵已含八步强版")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("register", "train", "verify"))
    parser.add_argument("seed", nargs="?", type=int, choices=(0, 1))
    args = parser.parse_args()
    if (args.action == "train") != (args.seed is not None):
        parser.error("只有 train 要求提供种子")
    torch.set_num_threads(1)
    guard.thread_counts()
    commit, case = source(), plan()
    preflight_versions([case])
    base = guard.personal_dir()
    data = base / "cache/gnntosnn-stage0/graphs"
    if data.resolve(strict=True) != data:
        raise ValueError("数据来源不符")
    guard.check_storage(data, case.cfg.dataset, base)
    exclude_old(base, case)
    root = registration(base, commit, create=args.action == "register")
    if args.action == "register":
        print("04d registered", commit, flush=True)
        return

    def preflight():
        if source() != commit or guard.personal_dir() != base:
            raise ValueError("代码或输出位置改变")
        exclude_old(base, case)
        registration(base, commit)
        guard.check_storage(data, case.cfg.dataset, root)

    if args.action == "train":
        seed = args.seed
        with guard.held_locks(root, "train", seed):
            work, target = coordinates(root, case, seed)
            resume = resume_allowed(work, target)
            card = guard.check_card()
            if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA RTX 6000D":
                raise RuntimeError("须由 lab-run 分配一张 6000D")
            print("04d train", commit, card, case.setting, seed, "resume", resume, flush=True)
            row = fit(case.path, data, root, seed, torch.device("cuda"), full=True,
                      results=root / "reports", resume=resume, direct=case.setting,
                      before_test=preflight)
            if read(target) != row:
                raise ValueError("报告落盘不一致")
            validate(row, case, seed, commit)
            check_files(root, row, case.cfg)
    else:
        with guard.held_locks(root, "timing", 0):
            seen = set()
            for seed in case.seeds:
                _, target = coordinates(root, case, seed)
                row = read(target)
                validate(row, case, seed, commit)
                check_files(root, row, case.cfg)
                if (row["weights_sha256"] in seen or target.with_suffix(".test-started.tmp").exists()
                        or target.with_suffix(".json.tmp").exists()):
                    raise ValueError("重复权重或评测未结束")
                seen.add(row["weights_sha256"])
                print("verified", seed, sha256(target))
    print("04d complete", args.action, args.seed, flush=True)


if __name__ == "__main__":
    main()
