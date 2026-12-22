"""任务 02 §7–10。分数单位为百分数或宏 F1。"""

import json
import math
import subprocess
from pathlib import Path
from statistics import mean, stdev

from gnn2snn.config import COMBINATIONS, MODELS, Config

ROOT = Path("results/stage0")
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


def read_score(file, cfg, seed, commit):
    report = json.loads(file.read_text(encoding="utf-8"))
    score = report["test_score"]
    if (report["commit"] != commit or report["mode"] != "full" or report["seed"] != seed
            or report["config"] != vars(cfg) or not math.isfinite(score)):
        raise ValueError(file)
    return score


def summary(root=ROOT):
    lines = ["# 阶段 0 教师复现", "",
             "四种子测试均值 ± 样本标准差。PascalVOC-SP 用宏 F1，其余为准确率（%）。"
             "按未舍入均值与任务 02 §10 比较。", "",
             "| 数据集 | 网络 | 测试 | 下限 | G0 |", "|---|---|---|---|---|"]
    commit = None
    for _, cfg in configurations():
        folder = root / "teachers" / cfg.dataset / cfg.model
        scores = []
        for seed in cfg.seeds:
            file = folder / f"seed{seed}.json"
            if commit is None:
                commit = json.loads(file.read_text(encoding="utf-8"))["commit"]
            scores.append(read_score(file, cfg, seed, commit))
        limit = LIMITS[cfg.dataset][cfg.model]
        floor = "—" if limit is None else f"{limit:.3f}"
        verdict = "不设下限" if limit is None else ("通过" if mean(scores) >= limit else "未通过")
        lines.append(f"| {cfg.dataset} | {cfg.model} | {mean(scores):.5f} ± {stdev(scores):.5f} "
                     f"| {floor} | {verdict} |")
    (root / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    summary()
