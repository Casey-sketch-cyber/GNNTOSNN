"""04f 例外归档。原训练程序仍会拒绝本批，复核失败绝不改为通过。"""
import argparse
import math
import os
from pathlib import Path
import re
import subprocess

import torch

import direct_guard as guard
from direct_export import read
import gin_mech_gate as gate
from gin_mech_probe import check_probe, unpack_bits
from gin_mech_repeat import FIRST, PASSES, validate_legacy
import gin_mech_run as original
from gin_study import content_hash, validation_count
from gnn2snn.teachers.state import sha256


def require_failure(path, case, row):
    """先确认原判失败，另查原校验在抛错后未能执行的项目。"""
    if case.key != gate.FAILED or case.old:
        raise ValueError("未获三方确认的记录不得隔离归档")
    try:
        original.validate_probe(path, case, row, gate.RUN)
    except ValueError as error:
        if str(error) != gate.REASON:
            raise
    else:
        raise ValueError("现场必须保持原失败")
    root = path.parent.parent
    p = read(path)
    event = read(root / "replays" / path.name)
    start = read(root / "begun" / path.name)
    identity = original.identity(gate.RUN, case, row)
    if (any(p[k] != v for k, v in identity.items()) or p["last_sha256"] != gate.PRESERVED["last"]
            or p["weights_sha256"] != gate.PRESERVED["best"]
            or p["card"] != 0 or row["card"] != 0 or not 0 < p["start_ns"] < p["end_ns"]
            or start != dict(probe=sha256(path), commit=gate.RUN)
            or event["mode"] != "original" or event["probe"] != start["probe"]
            or event["state_unchanged"] is not True
            or any(event[k] != p[k] for k in ("commit", "key", "card", "last_sha256", "weights_sha256"))):
        raise ValueError("隔离项来源不符")
    check_probe(p, case, row, replayed=True)
    expected = validation_count(row["val_score"])
    passes = event["passes"]
    if (len(passes) != PASSES or PASSES != 10 or p["val"]["correct"] != expected - 1
            or len({s["inputs"] for s in passes}) != 1
            or len({s["logits"] for s in passes}) != PASSES):
        raise ValueError("隔离项复测情况不符")
    for i, item in enumerate(passes, 1):
        if (item["index"] != i or not 0 <= item["max_change"] < math.inf
                or item["bits"] != p["val"]["bits"] or item["correct"] != expected - 1
                or int(unpack_bits(item["bits"]).sum()) != item["correct"]
                or not all(re.fullmatch("[0-9a-f]{64}", item[k]) for k in ("inputs", "logits"))):
            raise ValueError("未精确复现锁定的隔离条件")
    return dict(p, replay=event)


def file_set(root, name, expected):
    path = root / name
    if (path.is_symlink() or {p.name for p in path.iterdir()} != {k + ".json" for k in expected}):
        raise ValueError(f"{name} 清单缺失或多余")
    for k in expected:
        gate.regular(path / (k + ".json"))


def inventory(root, meta, *, base=None, old_only=False):
    """离线与服务器共用。服务器还应核实全部权重、断点和批日志。"""
    if old_only:
        return original.inventory(root, meta, old_only=True)
    if (meta["commit"] != gate.RUN or meta != read(gate.regular(root / "registration.json"))
            or meta != original.metadata(gate.RUN, meta["budget"], meta["card"])):
        raise ValueError("需使用原 04f 运行登记")
    validate_legacy(root, meta)
    original.verify_anchors(root, meta)
    gate.evidence(root, models=base is not None)
    jobs = original.selected(meta)
    fresh = {k for k, c in jobs.items() if not c.old}
    if len(jobs) != 192 or len(fresh) != 170 or gate.FAILED not in fresh:
        raise ValueError("隔离归档只允许原 192 项")
    file_set(root, "training", fresh)
    file_set(root, "probes", jobs)
    proof = gate.receipt(secondary=True)
    if base is not None:
        if (gate.progress(root, secondary=True) != proof
                or {p.name for p in (root / "models").iterdir()} != fresh):
            raise ValueError("批进度或模型目录与矩阵不符")
    seen, streams, files, items = set(), {}, {}, {}
    for key, case in jobs.items():
        row = original.row_for(root, case, gate.RUN)
        original.check_pair(case, row)
        digest = row["weights_sha256"]
        if not re.fullmatch("[0-9a-f]{64}", digest) or digest in seen:
            raise ValueError("不同训练的权重指纹缺失或重复")
        seen.add(digest)
        for epoch, value in enumerate(row["shuffle"]):
            if streams.setdefault((case.family, case.seed, epoch), value) != value:
                raise ValueError("配对采样器顺序不符")
        path = root / "probes" / (key + ".json")
        if key == gate.FAILED:
            record = require_failure(path, case, row)
        else:
            record = original.validate_probe(path, case, row, gate.RUN)
        if not case.old and row["card"] != record["card"]:
            raise ValueError("新训练体检与训练不是原卡")
        if base is not None and original.weights(base, root, case, row)[1] != record["last_sha256"]:
            raise ValueError("末轮断点变化")
        info = dict(probe=sha256(path), training=content_hash(row))
        if not case.old:
            info["training_file"] = sha256(root / "training" / path.name)
        if record["replay"] is not None:
            info["replay"] = sha256(gate.regular(root / "replays" / path.name))
            if key != FIRST:
                start = gate.regular(root / "begun" / path.name)
                if read(start) != dict(probe=info["probe"], commit=gate.RUN):
                    raise ValueError("复测开始标记不符")
                info["begun"] = sha256(start)
        info["status"] = "quarantined" if key == gate.FAILED else "verified"
        files[key] = info
        items[key] = case, row, record
    for folder, name in (("replays", "replay"), ("begun", "begun")):
        file_set(root, folder, {k for k, f in files.items() if name in f})
    failure = {gate.FAILED: dict(reason="no_match_in_ten", hashes=gate.PRESERVED,
                                 matched=0, total=PASSES, delta=-1)}
    seal = dict(status="sealed_with_quarantine", registration=content_hash(meta), files=files,
                quarantine=failure, progress=proof, verified=len(files)-1)
    return seal, items


def checked(root, meta, archive):
    path = gate.regular(root / "seal.json")
    seal, items = inventory(root, meta)
    if read(path) != dict(seal, archive_commit=archive):
        raise ValueError("带隔离记录的封存与原件不符")
    return items


def audit_sources():
    head = original.source()
    gate.verify_source(head)
    # 新增模块在运行提交中不存在。训练与原有验证脚本必须逐字节保持原样。
    subprocess.run(["git", "diff", "--quiet", "--exit-code", gate.RUN, "--",
                    "src", "configs", "requirements", "scripts",
                    ":(exclude)scripts/gin_mech_gate.py", ":(exclude)scripts/gin_mech_quarantine.py",
                    ":(exclude)scripts/gin_mech_forward.py", ":(exclude)scripts/report_gin_forward.py",
                    ":(exclude)scripts/report_gin_mechanism.py"], check=True)
    return head


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("preflight", "seal"))
    action = cli.parse_args().action
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise RuntimeError("封存只使用 CPU")
    torch.set_num_threads(1)
    guard.thread_counts()
    head = audit_sources()
    base = guard.personal_dir()
    root, meta = original.registry(base, gate.RUN)
    if action == "preflight":
        # 预检仅核对任务来源、已锁定的原件字节及已结束的原始失败队列，无模型前向。
        gate.evidence(root, models=True)
        for file, digest in gate.FAILURE_LOGS.items():
            gate.exact(root / "logs" / "g4f_main0" / file, digest)
        if (root / "seal.json").exists():
            raise FileExistsError("已有封存")
        print("preflight", head, "preserved", gate.FAILED)
        return
    with guard.held_locks(root, "timing", "freeze"):
        path = root / "seal.json"
        if path.exists() or path.is_symlink():
            raise FileExistsError("已有封存")
        seal, _ = inventory(root, meta, base=base)
        if (head != audit_sources() or original.registry(base, gate.RUN) != (root, meta)
                or gate.progress(root, secondary=True) != seal["progress"]):
            raise ValueError("封存期间来源变化")
        guard.write_record(path, dict(seal, archive_commit=head))
        print("sealed", len(seal["files"]), "verified", seal["verified"], "quarantined", gate.FAILED)


if __name__ == "__main__":
    main()
