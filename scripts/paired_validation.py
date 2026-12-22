"""在固定验证集上逐图配对。只输出汇总计数，不重评测试集，不选择新的权重。"""

import argparse
import json
from pathlib import Path
from statistics import mean, stdev

import torch
from torch_geometric.loader import DataLoader

from gnn2snn.config import Config
from gnn2snn.graphs import load_split
from gnn2snn.graphs.archives import ARCHIVES
from gnn2snn.graphs.datasets import SPLIT_SEED
from gnn2snn.stage0 import require_clean
from gnn2snn.teachers import Teacher
from gnn2snn.teachers.state import revision, sha256
from scripts.diagnose import change_one


VARIANTS = ("readout_l2", "positive_neighbors")


def selected(path, cfg, seed, variant, results, output):
    key = Path(cfg.dataset) / cfg.model / f"seed{seed}"
    folder = Path("diagnostics") / variant if variant else Path("full")
    weights = folder / key / "teacher.pt"
    file = (output / folder / key / "result.json" if variant
            else (results / key).with_suffix(".json"))
    doc = json.loads(file.read_bytes())
    expected = dict(
        mode="validation_only" if variant else "full",
        config=vars(cfg), config_path=path.as_posix(), config_sha256=sha256(path),
        archive_sha256=ARCHIVES[cfg.dataset][1], split_seed=SPLIT_SEED,
        seed=seed, batch_size=cfg.batch_size, selection="best_validation", epochs=cfg.epochs,
        weights_file=weights.as_posix(), weights_sha256=sha256(output / weights),
    )
    if variant:
        expected["variant"] = variant
        if any(k.startswith("test_") for k in doc):
            raise ValueError("诊断结果中不应含测试分数")
    for field, value in expected.items():
        if doc[field] != value:
            raise ValueError(f"{file} 的 {field} 不符")
    if [r["epoch"] for r in doc["history"]] != list(range(1, cfg.epochs + 1)):
        raise ValueError(f"{file} 轮次不连续")
    best = max(doc["history"], key=lambda r: r["val_score"])
    if (best["epoch"], best["val_score"]) != (doc["selected_epoch"], doc["val_score"]):
        raise ValueError(f"{file} 选轮错误")
    model = Teacher(cfg)
    if variant:
        change_one(model, variant)
    model.load_state_dict(torch.load(output / weights, map_location="cpu", weights_only=True))
    return model.double().eval(), doc


def paired(base, trial):
    if (base.shape != trial.shape or base.ndim != 1 or not base.numel()
            or base.dtype != torch.bool or trial.dtype != torch.bool):
        raise ValueError("需逐图对应的正确性向量")
    gained, lost = int((~base & trial).sum()), int((base & ~trial).sum())
    return dict(both_correct=int((base & trial).sum()), both_wrong=int((~base & ~trial).sum()),
                gained=gained, lost=lost, delta_pp=100 * (gained - lost) / base.numel())


@torch.inference_mode()
def compare(path, data, results, output, variants):
    cfg = Config.load(path)
    if (cfg.node_task or not cfg.plus or not variants or len(set(variants)) != len(variants)
            or not set(variants).issubset(VARIANTS)):
        raise ValueError("须为图分类强档，且对照不重复")
    val = load_split(data, cfg.dataset, "val")
    loader = DataLoader(val, batch_size=cfg.batch_size, shuffle=False)
    rows = []
    changes = {name: [] for name in variants}
    commits = {}
    for seed in cfg.seeds:
        models, docs = {}, {}
        for name in ("baseline", *variants):
            variant = "" if name == "baseline" else name
            model, doc = selected(path, cfg, seed, variant, results, output)
            if commits.setdefault(name, doc["commit"]) != doc["commit"]:
                raise ValueError(f"{name} 的种子来自不同提交")
            if variant:
                ref = docs["baseline"]
                if (any(ref[k] != doc[k] for k in ("versions", "gpu", "parameters"))
                        or any((a["epoch"], a["lr"]) != (b["epoch"], b["lr"])
                               for a, b in zip(doc["history"], ref["history"], strict=True))):
                    raise ValueError(f"{name} 配方或运行环境不同")
            models[name], docs[name] = model, doc
        hits = {name: [] for name in models}
        for batch in loader:
            batch.x = batch.x.double()
            for name, model in models.items():
                logits = model(batch)
                if not torch.isfinite(logits).all():
                    raise ValueError(f"{name} 出现非有限值")
                hits[name].append(logits.argmax(1) == batch.y.view(-1))
        hits = {name: torch.cat(batches) for name, batches in hits.items()}
        row = dict(seed=seed)
        for name, correct in hits.items():
            doc = docs[name]
            row[name] = dict(weights_sha256=doc["weights_sha256"], epoch=doc["selected_epoch"],
                             logged_percent=doc["val_score"],
                             cpu64_percent=100 * int(correct.sum()) / len(val))
            if name != "baseline":
                row[name].update(paired(hits["baseline"], correct))
                changes[name].append(correct.int() - hits["baseline"].int())
        rows.append(row)

    summary = {}
    for name, values in changes.items():
        shifts = [r[name]["delta_pp"] for r in rows]
        # 每张图只记一次，在四个种子上正确次数变化为 -4 到 +4。
        counts = torch.stack(values).sum(0)
        summary[name] = dict(mean_pp=mean(shifts), sample_sd_pp=stdev(shifts),
                             correct_count_changes={str(k): int((counts == k).sum())
                                                    for k in range(-len(rows), len(rows) + 1)})
    return dict(split="val", graphs=len(val), config=path.as_posix(), check_commit=revision(),
                commits=commits, rows=rows, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "data", "results", "output", "report"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--variants", nargs="+", choices=VARIANTS,
                        required=True)
    args = parser.parse_args()
    require_clean()
    if args.report.suffix != ".json" or args.report.exists():
        parser.error("--report 应指向新的 JSON 文件")
    torch.set_num_threads(1)
    report = compare(args.config, args.data, args.results, args.output, args.variants)
    with args.report.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["summary"])


if __name__ == "__main__":
    main()
