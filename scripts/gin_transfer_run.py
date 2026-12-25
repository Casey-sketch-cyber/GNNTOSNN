"""04g 独立训练入口，按 04f 公开进度确认设备交接，不读取 04f 分数。"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import sys

import torch

import direct_guard as guard
from direct_export import read
from gin_audit import TRAIN
from gin_fair import EVIDENCE, INPUT_SHA, inputs
from gin_inputs import DATASET
from gin_learn import data_pair, learn, read_row
from gin_mech_run import NAME as PREVIOUS, probe, validate_probe, weights
from gin_mechanism import cases
from gin_study import content_hash
from gin_transfer import LOCK, PLAN, build, check_pair, initial, jobs, reference, sites
from gnn2snn.teachers.state import revision, sha256, versions

NAME = "gnntosnn-04g-transfer"
BRANCH = "refs/remotes/origin/codex/gin-transfer"


def source():
    guard.check_sources()
    for name, mod in list(sys.modules.items()):
        if name.startswith("gin_") and Path(mod.__file__).resolve().parent != Path.cwd() / "scripts":
            raise RuntimeError("导入位于当前副本以外")
    commit = revision()
    if subprocess.check_output(["git", "rev-parse", BRANCH], text=True).strip() != commit:
        raise RuntimeError("迁移版本与移交不符")
    subprocess.run(["git", "merge-base", "--is-ancestor", LOCK, commit], check=True)
    subprocess.run(["git", "diff", "--quiet", "--exit-code", LOCK, "--",
                    str(PLAN), "tasks/04f-numerics.md", "src", "configs", "requirements",
                    "results/gin-verify", "scripts/direct_guard.py", "scripts/gin_learn.py",
                    "scripts/gin_inputs.py", "scripts/batch_packed.py", "scripts/gin_mechanism.py",
                    "scripts/gin_mech_probe.py", "scripts/gin_mech_repeat.py"], check=True)
    return commit


def required(card):
    if card not in (0, 1):
        raise ValueError("卡号错误")
    full = [c for c in cases() if not c.old]
    core = [c.key for c in full if c.stage == "mechanism"]
    assigned = [c.key for c in full if (c.family == "plus") == (card == 1)]
    if len(core) != 146 or len(full) != 170:
        raise ValueError("04f 清单变化")
    exits = ["g4f_main1"] if card else ["g4f_main0", "g4f_second0"]
    return sorted(set(core + assigned)), exits


def handover(previous, card):
    """只查日志中的核验标记、退出码及文件名，绝不读取前序分数。"""
    needed, exits = required(card)
    logs = previous / "logs"
    for run in exits:
        if (logs / run / "exit").read_text().strip() != "0":
            raise RuntimeError("04f 尚未正常退出")
    verified = set()
    for log in logs.glob("g4f_*/*.log"):
        for line in log.read_text(errors="ignore").splitlines():
            if line.startswith("verified "):
                verified.add(line.partition(" ")[2])
    for key in needed:
        if (key not in verified or any(not (previous / d / (key+".json")).is_file()
                                      for d in ("training", "probes"))):
            raise RuntimeError("04f 核心或当前卡尚未完成核验")
    return dict(card=card, required=len(needed), keys=content_hash(needed), exited=exits)


def initial_hashes():
    result = {}
    for job in jobs().values():
        count, init = initial(job)
        if count != 117850:
            raise ValueError("迁移初始参数量错误")
        result[job.key] = init
    return result


def matrix(inits):
    if set(inits) != set(jobs()) or not all(re.fullmatch("[0-9a-f]{64}", d) for d in inits.values()):
        raise ValueError("初值清单错误")
    result = {}
    for job in jobs().values():
        ref = reference(job)
        result[job.key] = dict(base=job.base.key, anchor=content_hash(ref), seed=job.seed,
                               prior_init=ref["init"], prior_weights=ref["weights_sha256"],
                               init=inits[job.key], parameters=117850, steps=job.steps, threshold=job.params.threshold)
    by_seed = {}
    for item in result.values():
        if by_seed.setdefault(item["seed"], item["init"]) != item["init"]:
            raise RuntimeError("两侧初值不同")
    return result


def metadata(commit, inits):
    if not re.fullmatch("[0-9a-f]{40}", commit) or sha256(EVIDENCE) != INPUT_SHA:
        raise ValueError("来源或输入不符")
    digest = hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return dict(name=NAME, commit=commit, plan_commit=LOCK, plan=digest, inputs=INPUT_SHA,
                anchor_commit=TRAIN, sites=sites(), matrix=matrix(inits))


def registry(base, commit, *, create=False):
    root = base / NAME
    external = base / (NAME + ".register.json")
    if (sha256(base / "gnntosnn-04e-inputs.json") != INPUT_SHA
            or read(EVIDENCE)["versions"] != versions()):
        raise RuntimeError("环境或输入与 04e 不符")
    meta = metadata(commit, initial_hashes())
    if create:
        if root.exists() or root.is_symlink() or external.exists() or external.is_symlink():
            raise FileExistsError("已经有迁移登记")
        root.mkdir(mode=0o700)
        (root / "logs").mkdir(mode=0o700)
        guard.write_record(external, meta)
        guard.write_record(root / "registration.json", meta)
    if (root.resolve(strict=True) != root or root.stat().st_uid != os.getuid()
            or external.is_symlink() or read(external) != meta
            or (root / "registration.json").is_symlink() or read(root / "registration.json") != meta):
        raise ValueError("迁移登记与当前来源不符")
    return root, meta

def released(card, commit):
    keys, exits = required(card)
    return dict(card=card, required=len(keys), keys=content_hash(keys), exited=exits, commit=commit)


def release(base, root, commit, *, admit=False):
    card = guard.check_card()["card"]
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA RTX 6000D":
        raise ValueError("需要一张 RTX 6000D")
    if admit and guard.gpu_pids(os.environ["CUDA_VISIBLE_DEVICES"]) - {os.getpid()}:
        raise RuntimeError("接手前需要空闲卡")
    proof = dict(handover(base / PREVIOUS, card), commit=commit)
    path = root / "release" / f"{card}.json"
    if admit:
        guard.write_record(path, proof)
    if proof != released(card, commit) or read(path) != proof or path.is_symlink():
        raise ValueError("04f 交接信息与卡不符")
    return card


def inventory(root, meta, *, base=None):
    commit = meta["commit"]
    if metadata(commit, {k: x["init"] for k, x in meta["matrix"].items()}) != meta:
        raise ValueError("登记与任务书不符")
    if read(root / "registration.json") != meta:
        raise ValueError("登记原件不符")
    ready = {}
    for path in sorted((root / "release").iterdir()):
        if (path.name not in ("0.json", "1.json") or path.is_symlink()
                or read(path) != released(int(path.stem), commit)):
            raise ValueError("交接文件错误")
        ready[path.stem] = sha256(path)
    queue = jobs()
    for folder in ("training", "probes"):
        paths = list((root / folder).iterdir())
        if ({p.name for p in paths} != {k + ".json" for k in queue}
                or any(p.is_symlink() for p in paths)):
            raise ValueError(f"{folder} 记录有缺失或多余")
    if base is not None and {p.name for p in (root / "models").iterdir()} != set(queue):
        raise ValueError("模型目录不齐")
    items, files, seen = {}, {}, set()
    for key, job in queue.items():
        row = read_row(root, job, commit)
        check_pair(job, row, registered=meta["matrix"][key]["init"])
        path = root / "probes" / (key+".json")
        survey = validate_probe(path, job, row, commit)
        if (any(str(w[0]) not in ready for w in row["windows"]) or survey["card"] != row["card"]
                or not re.fullmatch("[a-f0-9]{64}", row["weights_sha256"])
                or row["weights_sha256"] in seen):
            raise ValueError("权重重复或卡与交接不符")
        seen.add(row["weights_sha256"])
        if base is not None and weights(base, root, job, row)[1] != survey["last_sha256"]:
            raise ValueError("迁移断点变化")
        files[key] = dict(probe=sha256(path), training=content_hash(row))
        if survey["replay"] is not None:
            files[key]["replay"] = sha256(root / "replays" / path.name)
        items[key] = job, row, survey
    replays = {k+".json" for k, v in files.items() if "replay" in v}
    folder = root / "replays"
    actual = {p.name for p in folder.iterdir()} if folder.exists() else set()
    if actual != replays or folder.is_symlink():
        raise ValueError("复核清单不全")
    return dict(registration=content_hash(meta), release=ready, files=files), items


def train_and_probe(base, root, job, commit, device, card, pair):
    learn(job, root, commit, device, card, pair, build=build)
    # 中断可能发生在训练已提交、首次体检还没写入的间隙。
    # 先检查原卡，避免在别的卡上留下无法封存的首测。
    if read_row(root, job, commit)["card"] != card:
        raise ValueError("完成训练后须回到原卡体检")
    probe(base, root, job, commit, card, device, pair, builder=build, verify_pair=check_pair)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("register", "admit", "train", "seal"))
    cli.add_argument("keys", nargs="*")
    args = cli.parse_args()
    queue = jobs()
    if (bool(args.keys) != (args.action == "train") or len(args.keys) != len(set(args.keys))
            or not set(args.keys).issubset(queue)):
        cli.error("仅训练接受已登记的不重复组合")
    torch.set_num_threads(1)
    guard.thread_counts()
    commit, base = source(), guard.personal_dir()
    data = base / "cache/gnntosnn-stage0/graphs"
    guard.check_storage(data, DATASET, base)
    inputs(data)
    if args.action == "register":
        # 先确认本卡可用、核心齐备，再写任何登记。
        card = guard.check_card()["card"]
        handover(base / PREVIOUS, card)
        if guard.gpu_pids(os.environ["CUDA_VISIBLE_DEVICES"]) - {os.getpid()}:
            raise RuntimeError("接手时设备繁忙")
    root, meta = registry(base, commit, create=args.action == "register")
    if (root / "seal.json").exists():
        raise FileExistsError("迁移已封存")
    if args.action == "seal":
        with guard.held_locks(root, "timing", "freeze"):
            manifest, _ = inventory(root, meta, base=base)
            guard.write_record(root / "seal.json", manifest)
            print("sealed", len(manifest["files"]), flush=True)
        return
    if args.action in ("register", "admit"):
        with guard.held_locks(root, "train", "release"):
            if (root / "seal.json").exists():
                raise FileExistsError("迁移已封存")
            print("released", release(base, root, commit, admit=True), flush=True)
        return
    card = release(base, root, commit)
    pair = data_pair(data)
    device = torch.device("cuda")
    for key in args.keys:
        job = queue[key]
        with guard.held_locks(root, "train", key):
            if ((root / "seal.json").exists() or source() != commit or registry(base, commit)[1] != meta
                    or release(base, root, commit) != card):
                raise RuntimeError("封存、来源、登记或设备有变化")
            guard.check_storage(data, DATASET, root)
            train_and_probe(base, root, job, commit, device, card, pair)
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
