"""04f 服务器入口。先合成计时，再核对锚点，最后训练矩阵并封存。"""
import argparse
from dataclasses import asdict
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys
import time

import torch

import direct_guard as guard
from direct_export import read
from gin_audit import TRAIN
from gin_fair import EVIDENCE, INPUT_SHA, NAME as OLD, inputs
from gin_inputs import DATASET
from gin_learn import (check_checkpoint, data_pair, folders, learn, parameters, read_row)
from gin_mech_budget import estimate
from gin_mech_probe import check_probe, measure
from gin_mech_repeat import (FIRST, FIRST_DIR, ORIGINALS, PRIOR_CODE, RULE, RULE_LOCK,
                             check_replay, inherit, repeat, replay_required, validate_legacy)
from gin_mechanism import LOCK, PLAN, build, cases
from gin_study import RESULTS, content_hash
from gnn2snn.teachers.state import revision, seed_all, sha256, versions

NAME = FIRST_DIR + "-r1"
ORIGINAL = RESULTS / "fair"
BRANCH = "refs/remotes/origin/codex/gin-mechanism"


def source():
    guard.check_sources()
    for name, mod in list(sys.modules.items()):
        if name.startswith("gin_") and Path(mod.__file__).resolve().parent != Path.cwd() / "scripts":
            raise RuntimeError("干预实现的导入路径不符")
    head = revision()
    if subprocess.check_output(["git", "rev-parse", BRANCH], text=True).strip() != head:
        raise RuntimeError("移交分支与运行提交不符")
    subprocess.run(["git", "merge-base", "--is-ancestor", RULE_LOCK, head], check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", LOCK, "--", str(PLAN), str(RESULTS),
                    "src", "configs", "requirements", "scripts/gin_study.py", "scripts/gin_inputs.py",
                    "scripts/batch_packed.py", "scripts/direct_guard.py"], check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", RULE_LOCK, "--", str(RULE),
                    "scripts/gin_learn.py", "scripts/gin_mechanism.py", "scripts/gin_mech_budget.py",
                    "scripts/gin_mech_trace.py"], check=True)
    return head


def matrix():
    return {case.key: dict(case=asdict(case), recipe=case.base.key, steps=case.steps,
                           params=asdict(case.params), stage=case.stage) for case in cases()}


def metadata(commit, budget, card):
    if (not re.fullmatch("[0-9a-f]{40}", commit) or budget != estimate(budget["seconds"])
            or card not in (0, 1)):
        raise ValueError("移交或预算信息错误")
    plan = hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    rule = hashlib.sha256(RULE.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return dict(rule=rule, rule_commit=RULE_LOCK, name=NAME, commit=commit, plan=plan, plan_commit=LOCK, inputs=INPUT_SHA,
                anchor_commit=TRAIN, matrix=content_hash(matrix()), budget=budget, card=card)


def registry(base, commit, info=None):
    root = base / NAME
    external = base / (NAME + ".register.json")
    if (sha256(base / "gnntosnn-04e-inputs.json") != INPUT_SHA or sha256(EVIDENCE) != INPUT_SHA
            or read(EVIDENCE)["versions"] != versions()):
        raise RuntimeError("版本或逐批输入凭据不符")
    if info is not None:
        if external.exists() or external.is_symlink() or root.exists() or root.is_symlink():
            raise FileExistsError("本次研究已有登记或产物")
        prior = read(base / FIRST_DIR / "registration.json")
        meta = metadata(commit, prior["budget"], prior["card"])
        root.mkdir(mode=0o700)
        (root / "logs").mkdir()
        inherit(base, root)
        validate_legacy(root, meta)
        guard.write_record(external, meta)
        guard.write_record(root / "registration.json", meta)
    old = read(external)
    if (old != metadata(commit, old["budget"], old["card"]) or external.is_symlink()
            or root.resolve(strict=True) != root or root.stat().st_uid != os.getuid()
            or read(root / "registration.json") != old):
        raise RuntimeError("04f 绑定失效")
    validate_legacy(root, old)
    return root, old


def selected(meta, old_only=False):
    return {c.key: c for c in cases() if c.variant not in meta["budget"]["excluded"]
            and (c.old or not old_only)}


def row_for(root, case, commit):
    if case.old:
        return read_row(ORIGINAL, case.base, TRAIN)
    return read_row(root, case, commit)


def weights(base, root, case, row):
    store, job = (base / OLD, case.base) if case.old else (root, case)
    folder, path = folders(store, job)
    if (folder.resolve(strict=True) != folder or read(path) != row or any(
            (folder / name).is_symlink() for name in ("best.pt", "last.pt"))):
        raise ValueError("训练记录或权重来源错误")
    return check_checkpoint(folder, row), sha256(folder / "last.pt")


def identity(commit, case, row):
    return dict(commit=commit, case=asdict(case), key=case.key, training_key=row["key"],
                training_commit=row["commit"], training_sha256=content_hash(row),
                selected_epoch=row["selected_epoch"], weights_sha256=row["weights_sha256"])


def check_pair(case, row):
    anchor = read_row(ORIGINAL, case.base, TRAIN)
    common = min(row["epochs"], anchor["epochs"])
    if (row["parameters"] != anchor["parameters"] or row["versions"] != anchor["versions"]
            or (case.variant != "ainit" and row["init"] != anchor["init"])
            or (case.variant == "ainit" and row["init"] == anchor["init"])
            or len(row["shuffle"]) != row["epochs"]
            or row["shuffle"][:common] != anchor["shuffle"][:common]):
        raise ValueError(f"{case.key} 初始化、版本、参数量或采样不匹配")


def validate_probe(path, case, row, commit):
    record = read(path)
    target = path.parent.parent / "replays" / path.name
    event = read(target) if target.exists() else None
    check_replay(record, row, event, sha256(path), commit)
    if case.key in ORIGINALS:
        commit = PRIOR_CODE
    if (any(record.get(k) != v for k, v in identity(commit, case, row).items())
            or not re.fullmatch("[0-9a-f]{64}", record["last_sha256"])
            or not 0 < record["start_ns"] < record["end_ns"] or record["card"] not in (0, 1)):
        raise ValueError("体检错配")
    check_probe(record, case, row, replayed=event is not None)
    return dict(record, replay=event)


def probe(base, root, case, commit, card, device, pair, *, builder=build, verify_pair=check_pair):
    """04f 和 04g 共用同一首次体检与数值复核，配对条件由各自锁定的方案提供。"""
    row = row_for(root, case, commit)
    verify_pair(case, row)
    state, last = weights(base, root, case, row)
    path = root / "probes" / (case.key + ".json")
    if not path.exists():
        seed_all(case.seed)
        model = builder(case, case.config())
        if parameters(model) != (row["parameters"], row["init"]):
            raise ValueError("模型初始化无法复现")
        model.load_state_dict(state, strict=True)
        start = time.time_ns()
        data = measure(model.to(device), case, pair, device)
        record = dict(**identity(commit, case, row), card=card, last_sha256=last,
                      start_ns=start, end_ns=time.time_ns(), **data)
        guard.write_record(path, record)
    record = read(path)
    target = root / "replays" / path.name
    if replay_required(record, row) and not target.exists():
        if case.key == FIRST or record["card"] != card or record["last_sha256"] != last:
            raise ValueError("复测缺少旧证据或设备、断点不匹配")
        # 一次性标识先于补测，失败也不能自动重试。
        guard.write_record(root / "begun" / path.name, dict(probe=sha256(path), commit=commit))
        seed_all(case.seed)
        retry = builder(case, case.config()).to(device)
        retry.load_state_dict(state, strict=True)
        passes = repeat(retry, case, pair[1], device)
        intact = all(torch.equal(v.cpu(), state[k]) for k, v in retry.state_dict().items())
        guard.write_record(target, dict(mode="original", commit=commit, card=card, key=case.key,
                                        last_sha256=last, weights_sha256=row["weights_sha256"],
                                        probe=sha256(path), passes=passes, state_unchanged=intact))
    record = validate_probe(path, case, row, commit)
    if record["last_sha256"] != last:
        raise ValueError("体检后断点变化")
    print("verified", case.key, flush=True)


def inventory(root, meta, *, old_only=False, base=None):
    validate_legacy(root, meta)
    jobs = selected(meta, old_only)
    commit = meta["commit"]
    if not old_only:
        for directory, expected in (("probes", set(jobs)),
                                    ("training", {k for k, c in jobs.items() if not c.old})):
            if {p.name for p in (root / directory).iterdir()} != {k+".json" for k in expected}:
                raise ValueError(f"{directory} 有缺项、多项或未完成记录")
        if base is not None and {p.name for p in (root / "models").iterdir()} != {
                k for k, c in jobs.items() if not c.old}:
            raise ValueError("模型目录不完整")
    seen, streams, files, items = set(), {}, {}, {}
    for key, case in jobs.items():
        row = row_for(root, case, commit)
        check_pair(case, row)
        if (not re.fullmatch("[0-9a-f]{64}", row["weights_sha256"])
                or row["weights_sha256"] in seen):
            raise ValueError("不同设置复用了权重")
        seen.add(row["weights_sha256"])
        for epoch, value in enumerate(row["shuffle"]):
            if streams.setdefault((case.family, case.seed, epoch), value) != value:
                raise ValueError("配对采样器顺序不符")
        path = root / "probes" / (key + ".json")
        record = validate_probe(path, case, row, commit)
        if base is not None and weights(base, root, case, row)[1] != record["last_sha256"]:
            raise ValueError("权重或断点变化")
        files[key] = dict(probe=sha256(path), training=content_hash(row))
        if record["replay"] is not None:
            files[key]["replay"] = sha256(root / "replays" / path.name)
        items[key] = case, row, record
    if not old_only:
        needed = {k+".json" for k in files if "replay" in files[k]}
        if {p.name for p in (root / "replays").iterdir()} != needed:
            raise ValueError("复测文件清单不一致")
    seal = dict(registration=content_hash(meta), files=files)
    return seal, items


def verify_anchors(root, meta):
    if inventory(root, meta, old_only=True)[0] != read(root / "anchors.json"):
        raise ValueError("旧档尚未核验或发生变化")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "anchors", "confirm", "train", "seal"))
    cli.add_argument("keys", nargs="*")
    args = cli.parse_args()
    if args.action != "train" and args.keys or len(set(args.keys)) != len(args.keys):
        cli.error("索引只能给训练使用，且不得重复")
    torch.set_num_threads(1)
    guard.thread_counts()
    commit, base = source(), guard.personal_dir()
    data = base / "cache/gnntosnn-stage0/graphs"
    guard.check_storage(data, DATASET, base)
    inputs(data)
    if args.action == "register":
        root, meta = registry(base, commit, guard.check_card())
        print("budget", meta["budget"], flush=True)
        return
    root, meta = registry(base, commit)
    if (root / "seal.json").exists():
        raise RuntimeError("任务已封存")
    if args.action in ("seal", "confirm"):
        with guard.held_locks(root, "timing", "freeze"):
            old = args.action == "confirm"
            if not old:
                verify_anchors(root, meta)
            payload, _ = inventory(root, meta, old_only=old, base=base)
            guard.write_record(root / ("anchors.json" if old else "seal.json"), payload)
            print("sealed", len(payload["files"]), flush=True)
        return
    info = guard.check_card()
    device, card = torch.device("cuda"), info["card"]
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA RTX 6000D":
        raise ValueError("需要一张 RTX 6000D")
    if args.action == "anchors":
        if (root / "anchors.json").exists():
            raise RuntimeError("锚点已封存")
        queue = list(selected(meta, True).values())
    else:
        verify_anchors(root, meta)
        jobs = selected(meta)
        if not args.keys or any(k not in jobs or jobs[k].old for k in args.keys):
            raise ValueError("只接受已登记且未裁剪的新配置")
        queue = [jobs[k] for k in args.keys]
    pair = data_pair(data)
    for case in queue:
        with guard.held_locks(root, "train", case.key):
            if ((root / "seal.json").exists() or source() != commit or registry(base, commit)[0] != root
                    or guard.check_card()["card"] != card):
                raise RuntimeError("封存状态、代码、登记或设备发生变化")
            guard.check_storage(data, DATASET, root)
            if not case.old:
                learn(case, root, commit, device, card, pair, build=build)
            probe(base, root, case, commit, card, device, pair)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
