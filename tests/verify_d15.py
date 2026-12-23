"""把选中的 D15 权重移入官方零边特征层，在 CPU 双精度下核对完整验证集。"""

import argparse
import json
import math
from pathlib import Path

import torch
from reference.generate import PLUS_REPO, gine_forward, gine_key, gine_model
from torch_geometric.loader import DataLoader
from verify_trained import verify

from gnn2snn.graphs import load_split
from gnn2snn.stage0 import D15_VARIANT, ORIGINAL_COMMIT, ROOT, d15_configurations, read_score
from gnn2snn.teachers.state import revision, versions


def check_recipe(cfg, original, new):
    fields = ("config_sha256", "archive_sha256", "gpu", "versions", "batch_size",
              "parameters", "selection", "split_seed", "seed")
    if any(original[k] != new[k] for k in fields):
        raise ValueError("新旧配方或环境不一致")
    if not len(original["history"]) == len(new["history"]) == cfg.epochs:
        raise ValueError("训练轮次不完整")
    for i, (old, row) in enumerate(zip(original["history"], new["history"], strict=True)):
        if i < cfg.warmup:
            rate = cfg.lr * max(1e-6, i / cfg.warmup)
        else:
            progress = (i - cfg.warmup) / (cfg.epochs - cfg.warmup)
            rate = cfg.lr * (1 + math.cos(math.pi * progress)) / 2
        if (old["epoch"] != i + 1 or row["epoch"] != i + 1 or old["lr"] != row["lr"]
                or not math.isclose(rate, row["lr"], rel_tol=1e-12, abs_tol=1e-16)):
            raise ValueError(f"第 {i + 1} 轮学习率不符")


@torch.inference_mode()
def compare(model, ref, loader):
    model.double().eval()
    state = model.state_dict()
    mapping = {k: gine_key(k) for k in ref.state_dict()}
    if set(mapping.values()) != set(state) or len(mapping) != len(state):
        raise ValueError("参考层与正式权重无法一一对应")
    ref.load_state_dict({k: state[v] for k, v in mapping.items()}, strict=True)
    correct, changed, count, error = 0, 0, 0, 0.0
    for batch in loader:
        batch.x = batch.x.double()
        expected = gine_forward(ref, batch)
        logits = model(batch)
        torch.testing.assert_close(logits, expected, rtol=1e-12, atol=1e-12)
        error = max(error, (logits - expected).abs().max().item())
        predictions = expected.argmax(1)
        correct += int((predictions == batch.y.view(-1)).sum())
        changed += int((predictions != logits.argmax(1)).sum())
        count += batch.num_graphs
    if not count or count != len(loader.dataset) or changed:
        raise ValueError("验证集覆盖不完整或两种实现的预测有差异")
    return dict(graphs=count, correct=correct, cpu64_percent=100 * correct / count,
                max_abs_logit_error=error, differing_predictions=changed)


def audit(root, output, data, repo, commit):
    rows = []
    for path, cfg in d15_configurations():
        val = load_split(data, cfg.dataset, "val")
        loader = DataLoader(val, batch_size=cfg.batch_size, shuffle=False)
        ref = gine_model(repo, cfg)
        for seed in cfg.seeds:
            key = Path(cfg.dataset) / cfg.model / f"seed{seed}.json"
            base = root / "teachers" / key
            results = root / "d15/teachers"
            read_score(base, cfg, seed, ORIGINAL_COMMIT)
            model, digest = verify(path, cfg, seed, commit, results, output, d15=True)
            report = json.loads((results / key).read_bytes())
            check_recipe(cfg, json.loads(base.read_bytes()), report)
            row = dict(config_path=path.as_posix(), seed=seed, weights_sha256=digest,
                       selected_epoch=report["selected_epoch"], logged_percent=report["val_score"],
                       lr_epochs_checked=report["epochs"], **compare(model, ref, loader))
            rows.append(row)
            print(cfg.dataset, seed, row["logged_percent"], row["cpu64_percent"], flush=True)
    return dict(training_commit=commit, original_commit=ORIGINAL_COMMIT, check_commit=revision(),
                versions=versions(), variant=D15_VARIANT, split="val", reference_commit=PLUS_REPO,
                reference_layer="GINEConvLayer", edge_features="zero", rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    for name in ("data", "output", "repo", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--d15-commit", required=True)
    args = parser.parse_args()
    if args.report.suffix != ".json" or args.report.exists():
        parser.error("--report 须为新的 JSON 文件")
    torch.set_num_threads(1)
    checks = audit(args.root, args.output, args.data, args.repo, args.d15_commit)
    with args.report.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(checks, indent=2, allow_nan=False) + "\n")
