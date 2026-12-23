"""任务 02 §7–10。分数单位为百分数或宏 F1。"""

import argparse
import json
import math
import subprocess
from pathlib import Path
from statistics import mean, stdev

from gnn2snn.config import COMBINATIONS, MODELS, Config

ROOT = Path("results/stage0")
ORIGINAL_COMMIT = "0c695b57189e743a52334c3b32369fbbf9796e5e"
D15_VARIANT = "positive_neighbors"
LIMITS = {
    "mnist-sp": dict(zip(MODELS, (89.620, 95.985, 90.305, 94.840, 97.653, 97.155), strict=True)),
    "cifar10-sp": dict(zip(MODELS, (53.642, 53.728, 54.137, 55.840, 67.756, 67.696), strict=True)),
    "pascalvoc-sp": {"gcn_plus": 0.284},
    "mnist-75": dict.fromkeys(COMBINATIONS["mnist-75"]),
}


def require_clean():
    if subprocess.check_output(["git", "rev-parse", "--show-prefix"]).strip():
        raise RuntimeError("请从仓库根目录运行")
    changes = subprocess.check_output([
        "git", "status", "--porcelain", "--untracked-files=all", "--",
        "src", "scripts", "configs", "requirements",
    ])
    if changes:
        raise RuntimeError("训练代码、配置或依赖有未提交改动")


def configurations():
    for dataset, models in COMBINATIONS.items():
        for model in models:
            path = Path("configs") / dataset / f"{model}.json"
            cfg = Config.load(path)
            if (cfg.dataset, cfg.model) != (dataset, model):
                raise ValueError(path)
            yield path, cfg


def eligible(cfg, score):
    limit = LIMITS[cfg.dataset][cfg.model]
    return limit is None or score >= round(limit - (0.01 if cfg.node_task else 1), 3)


def d15_configurations():
    return [(path, cfg) for path, cfg in configurations() if cfg.model == "gin_plus"]


def source(root, cfg, original_commit, d15_commit):
    """只按预先指定的网络选择来源，不按分数或可用文件回退。"""
    if d15_commit is not None and cfg.model == "gin_plus":
        if not d15_commit or d15_commit == original_commit:
            raise ValueError("D15 须指定新的独立提交")
        return root / "d15", d15_commit
    return root, original_commit


def read_score(file, cfg, seed, commit, *, d15=False):
    report = json.loads(file.read_text(encoding="utf-8"))
    score = report["test_score"]
    if (report["commit"] != commit or report["mode"] != "full" or report["seed"] != seed
            or report["config"] != vars(cfg) or not math.isfinite(score)):
        raise ValueError(file)
    if d15:
        if (cfg.model != "gin_plus" or report.get("variant") != D15_VARIANT
                or report.get("training_commit") != commit or report.get("evaluation_commit") != commit
                or report.get("test_evaluations") != 1):
            raise ValueError(f"{file} 的 D15 身份或评测次数不符")
    elif "variant" in report:
        raise ValueError(f"{file} 不是原版结果")
    return score


def summary(root=ROOT, d15_commit=None):
    lines = ["# 阶段 0 教师复现", "",
             "四种子测试均值 ± 样本标准差。PascalVOC-SP 用宏 F1，其余为准确率（%）。"
             "按未舍入均值与任务 02 §10 比较。", "",
             "| 数据集 | 网络 | 测试 | 下限 | G0 |", "|---|---|---|---|---|"]
    original = ORIGINAL_COMMIT if d15_commit is not None else None
    target = root
    if d15_commit is not None:
        target = root / "d15"
        lines[2:2] = [
            f"GIN+ 统一用 D15 的 12 次重训（`{d15_commit}`），其余 52 次沿用原版"
            f"（`{original}`）。[原版汇总](../summary.md)单独保留。", ""
        ]
    for _, cfg in configurations():
        base, commit = source(root, cfg, original, d15_commit)
        folder = base / "teachers" / cfg.dataset / cfg.model
        scores = []
        for seed in cfg.seeds:
            file = folder / f"seed{seed}.json"
            if commit is None:
                original = commit = json.loads(file.read_text(encoding="utf-8"))["commit"]
            scores.append(read_score(file, cfg, seed, commit, d15=base != root))
        limit = LIMITS[cfg.dataset][cfg.model]
        floor = "—" if limit is None else f"{limit:.3f}"
        verdict = "不设下限" if limit is None else ("通过" if mean(scores) >= limit else "未通过")
        lines.append(f"| {cfg.dataset} | {cfg.model} | {mean(scores):.5f} ± {stdev(scores):.5f} "
                     f"| {floor} | {verdict} |")
    (target / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d15-commit", help="指定后生成 52 + 12 汇总，保留原版")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    summary(args.root, args.d15_commit)
