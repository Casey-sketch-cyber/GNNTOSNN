"""04e 独立的封存、一次评测和完整性复核入口。训练过程中不得用此脚本。"""
import argparse
import subprocess
from time import perf_counter

import numpy as np
import torch

import direct_guard as guard
from direct_export import read
from gin_audit import TRAIN, audit_tests, check_freeze, check_test, claim, inventory
from gin_fair import inputs, registry
from gin_inputs import DATASET, digest, make_loader
from gin_learn import check_checkpoint, folders, network, parameters
from gin_study import RESULTS
from gnn2snn.graphs import load_split
from gnn2snn.teachers.state import revision, seed_all, sha256


def source():
    guard.check_sources()
    head = revision()
    ref = "refs/remotes/origin/codex/gin-verify"
    if subprocess.check_output(["git", "rev-parse", ref], text=True).strip() != head:
        raise RuntimeError("未使用已移交的评测版本")
    # 评测时的模型、数据、训练和选择逻辑必须与实际训练提交完全一样。
    subprocess.run(["git", "diff", "--exit-code", TRAIN, "HEAD", "--", "src", "configs",
                    "scripts/gin_fair.py", "scripts/gin_study.py", "scripts/gin_inputs.py",
                    "scripts/gin_learn.py", "scripts/batch_packed.py", "scripts/direct_guard.py",
                    "tasks/04e-codex-gin-fair.md", str(RESULTS/"inputs.json")], check=True)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", "tasks", "results"], check=True)
    return head


def restore(root, job, row):
    folder, _ = folders(root, job)
    seed_all(job.seed)
    model = network(job, job.config())
    if parameters(model) != (row["parameters"], row["init"]):
        raise ValueError("初始权重摘要或网络参数数量不符")
    model.load_state_dict(check_checkpoint(folder, row), strict=True)
    return model.eval()


def predict(model, loader, device):
    started = perf_counter()
    losses, labels, hits = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            logits, y = model(batch), batch.y.view(-1)
            if logits.shape != (y.numel(), 10):
                raise ValueError("分类输出维数不符")
            losses.append(torch.nn.functional.cross_entropy(logits, y).double())
            hits.append(logits.argmax(-1) == y)
            labels.append(y)
    correct = torch.cat(hits).cpu().numpy()
    loss = torch.stack(losses).mean().item()
    order = digest(torch.cat(labels))
    n = len(correct)
    if n != 10000:
        raise ValueError("测试图数不符")
    return dict(n=n, correct=int(correct.sum()), accuracy=int(correct.sum())/100,
                loss=loss, test_evaluations=1, order_hash=order,
                correct_bits=np.packbits(correct).tobytes().hex(),
                seconds=perf_counter()-started)


def once(place, proof, evaluate):
    """创建目录即占用。即使崩溃未留下报告，也绝不在此处再次加载测试数据。"""
    place.mkdir(mode=0o700, parents=True, exist_ok=False)
    guard.sync_dir(place.parent)
    guard.write_record(place / "claim.json", proof)
    marker = place / "started"
    marker.touch(exist_ok=False)
    guard.sync_file(marker)
    guard.sync_dir(place)
    row = {**evaluate(), **proof}
    check_test(row, proof)
    guard.write_record(place / "report.json", row)
    if read(place / "report.json") != row:
        raise ValueError("结果落盘不一致")
    marker.unlink()
    guard.sync_dir(place)


def ensure_empty(root):
    for key in ("evaluation", "freeze.json", "freeze.pending", "verified.json", "verified.pending"):
        if (root / key).exists() or (root / key).is_symlink():
            raise FileExistsError("已有封存或评测证据")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("freeze", "evaluate", "verify"))
    args = cli.parse_args()
    torch.set_num_threads(1)
    guard.thread_counts()
    commit = source()
    base = guard.personal_dir()
    root = registry(base, TRAIN)
    data = base / "cache/gnntosnn-stage0/graphs"
    inputs(data)
    guard.check_storage(data, DATASET, root)
    with guard.held_locks(root, "timing", "audit"):
        if args.action == "freeze":
            ensure_empty(root)
        manifest, rows, tests = inventory(root, lambda job, row: restore(root, job, row))
        if args.action == "freeze":
            guard.write_record(root / "freeze.json", dict(commit=commit, manifest=manifest))
            print("sealed", len(rows), len(tests), sha256(root / "freeze.json"), flush=True)
            return
        seal = check_freeze(root, manifest, commit)
        if args.action == "evaluate":
            if (root / "evaluation").exists() or (root / "verified.json").exists():
                raise FileExistsError("已有评测痕迹，停止并交双方复核")
            card = guard.check_card()
            device = torch.device("cuda")
            if (torch.cuda.device_count() != 1 or card["other_processes"]
                    or torch.cuda.get_device_name() != "NVIDIA RTX 6000D"):
                raise RuntimeError("请使用一张空闲 RTX 6000D")
            folder = root / "evaluation"
            folder.mkdir(mode=0o700, exist_ok=False)
            guard.sync_dir(root)
            for i, (key, job) in enumerate(sorted(tests.items()), 1):
                model = restore(root, job, rows[key]).to(device)
                guard.check_storage(data, DATASET, root)
                if registry(base, TRAIN) != root or sha256(root / "freeze.json") != seal:
                    raise RuntimeError("评测前登记或封存记录改变")

                def evaluate():
                    dataset = load_split(data, DATASET, "test")
                    loader = make_loader(dataset, job.config().batch_size)
                    return predict(model, loader, device)

                once(folder / key, claim(job, rows[key], seal, commit), evaluate)
                del model
                torch.cuda.empty_cache()
                print("completed", i, "/", len(tests), flush=True)
        _, hashes = audit_tests(root, tests, rows, seal, commit)
        receipt = dict(seal_sha256=seal, reports=hashes, commit=commit)
        if args.action == "verify":
            target = root / "verified.json"
            if not target.exists():
                guard.write_record(target, receipt)
            if read(target) != receipt:
                raise ValueError("评测凭据与核验摘要不符")
        print("checked", len(rows), "runs", len(hashes), "assessments", flush=True)


if __name__ == "__main__":
    main()
