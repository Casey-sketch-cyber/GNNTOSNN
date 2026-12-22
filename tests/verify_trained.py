"""在服务器上逐份校验权重和轮末断点。在固定合成小图上复查 D12，不读取数据集。"""

import argparse
import json
import math
from pathlib import Path

import torch
from reference.fixed import INPUT_SEED, inputs
from torch_geometric.data import Batch, Data

from gnn2snn.config import INPUT_DIMS
from gnn2snn.convert import check_split, convergence
from gnn2snn.graphs.archives import ARCHIVES
from gnn2snn.graphs.datasets import SPLIT_SEED
from gnn2snn.stage0 import ROOT, configurations, read_score
from gnn2snn.teachers import Teacher
from gnn2snn.teachers.engine import should_stop
from gnn2snn.teachers.state import revision, sha256


def verify(path, cfg, seed, commit, results, output):
    key = Path(cfg.dataset) / cfg.model / f"seed{seed}"
    file = (results / key).with_suffix(".json")
    if file.with_suffix(".test-started.tmp").exists():
        raise RuntimeError(f"{key} 存在测试标记，请先核查")
    score = read_score(file, cfg, seed, commit)
    report = json.loads(file.read_text(encoding="utf-8"))
    folder = output / "full" / key
    weights = folder / "teacher.pt"
    expected = {
        "config_path": path.as_posix(),
        "config_sha256": sha256(path),
        "archive_sha256": ARCHIVES[cfg.dataset][1],
        "weights_file": weights.relative_to(output).as_posix(),
        "weights_sha256": sha256(weights),
        "selection": "best_validation" if cfg.plus else "last",
        "metric": "macro_f1" if cfg.node_task else "accuracy_percent",
        "batch_size": cfg.batch_size,
        "split_seed": SPLIT_SEED,
    }
    for field, value in expected.items():
        if report[field] != value:
            raise ValueError(f"{key} 的 {field} 不一致")
    if not 0 <= score <= (1 if cfg.node_task else 100) or not math.isfinite(report["test_loss"]):
        raise ValueError(f"{key} 测试指标异常")

    history = report["history"]
    epochs = report["epochs"]
    if not history or [r["epoch"] for r in history] != list(range(1, epochs + 1)):
        raise ValueError(f"{key} 训练记录不连续")
    if not all(math.isfinite(v) for r in history for v in r.values()):
        raise ValueError(f"{key} 存在非有限数值")
    chosen = max(history, key=lambda x: x["val_score"]) if cfg.plus else history[-1]
    if chosen["epoch"] != report["selected_epoch"] or chosen["val_score"] != report["val_score"]:
        raise ValueError(f"{key} 选轮错误")

    ckpt = torch.load(folder / "checkpoint.pt", weights_only=True, map_location="cpu")
    lr = ckpt["optimizer"]["param_groups"][0]["lr"]
    if (not ckpt["done"] or epochs > cfg.epochs
            or not should_stop(cfg, epochs, lr, ckpt["elapsed"])
            or ckpt["history"] != history or ckpt["selected_epoch"] != chosen["epoch"]
            or ckpt["elapsed"] != report["elapsed_seconds"]
            or ckpt["peak"] != report["peak_allocated_bytes"]
            or any(report[k] != v for k, v in ckpt["meta"].items())):
        raise ValueError(f"{key} 断点与结果不符")

    model = Teacher(cfg).eval()
    state = torch.load(weights, weights_only=True, map_location="cpu")
    model.load_state_dict(state, strict=True)
    if (sum(p.numel() for p in model.parameters()) != report["parameters"]
            or state.keys() != ckpt["selected"].keys()
            or not all(torch.equal(v, ckpt["selected"][k]) and torch.isfinite(v).all()
                       for k, v in state.items())):
        raise ValueError(f"{key} 权重或参数量异常")
    return model, report["weights_sha256"]


def probe(model):
    """只换成已选中的权重。输入、精度、初始膜电位和时间步与小图测试相同。"""
    batch = Batch.from_data_list([
        Data(x=x, edge_index=edges) for x, edges in inputs(INPUT_DIMS[model.cfg.dataset])
    ])
    model.double()
    split = check_split(model, batch)
    errors = convergence(model, batch)
    return {
        "max_relu_error": max(split["relu_errors"]),
        "logit_error": split["logit_error"],
        "min_dynamic": min(split["dynamic_min"], default=None),
        "output_error": errors,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="训练使用的仓库外输出目录")
    parser.add_argument("--results", type=Path, default=ROOT / "teachers")
    parser.add_argument("--commit", required=True, help="正式训练提交完整 SHA")
    parser.add_argument("--report", type=Path, help="指定时另在固定小图上复查并记录误差")
    args = parser.parse_args()
    if args.report and (args.report.suffix != ".json" or args.report.exists()):
        parser.error("--report 须为新的 JSON 文件，避免覆盖已有结果")
    torch.set_num_threads(1)
    jobs = [(path, cfg, seed) for path, cfg in configurations() for seed in cfg.seeds]
    expected = {args.results / cfg.dataset / cfg.model / f"seed{seed}.json"
                for _, cfg, seed in jobs}
    actual = set(args.results.rglob("*.json"))
    if expected != actual:
        raise ValueError(f"缺 {len(expected - actual)} 份，多 {len(actual - expected)} 份")
    rows = []
    for path, cfg, seed in jobs:
        model, digest = verify(path, cfg, seed, args.commit, args.results, args.output)
        if args.report:
            rows.append(dict(config_path=path.as_posix(), seed=seed, weights_sha256=digest,
                             **probe(model)))
        print(cfg.dataset, cfg.model, seed, digest, flush=True)
    if args.report:
        result = dict(commit=args.commit, check_commit=revision(), input_seed=INPUT_SEED, rows=rows)
        text = json.dumps(result, indent=2, allow_nan=False) + "\n"
        with args.report.open("x", encoding="utf-8") as stream:
            stream.write(text)


if __name__ == "__main__":
    main()
