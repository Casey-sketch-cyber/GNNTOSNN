"""用独占单卡计时和实际轮数重算方案 §13.1 的净训练预算。"""

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean

from gnn2snn.stage0 import D15_VARIANT, ORIGINAL_COMMIT, ROOT, configurations, read_score, source


def measured(part, count):
    seconds = part["seconds"]
    if (len(seconds) != count or not all(math.isfinite(s) and s > 0 for s in seconds)
            or not math.isclose(mean(seconds[1:]), part["mean_seconds"])
            or part["peak_allocated_bytes"] <= 0):
        raise ValueError("计时不完整，或未正确排除预热轮")
    return mean(seconds[1:])


def teacher_group(cfg):
    if cfg.node_task:
        return "PascalVOC-SP 教师"
    if cfg.dataset == "mnist-75":
        return "MNIST-75 教师"
    if cfg.plus:
        return "强档教师"
    return "MLP 对照" if cfg.model == "mlp" else "标准档教师"


def timing_rows(root, cases, commit, *, d15=False):
    timing = json.loads((root / "timing.json").read_text(encoding="utf-8"))
    rows = {item["config_path"]: item for item in timing}
    if len(timing) != len(rows) or set(rows) != {path.as_posix() for path, _ in cases}:
        raise ValueError("计时中有多余、重复或缺失的组合")
    for row in timing:
        if row["commit"] != commit or (d15 and row.get("variant") != D15_VARIANT):
            raise ValueError("计时身份不符")
    return rows


def budget(root, d15_commit=None):
    cases = list(configurations())
    original = ORIGINAL_COMMIT if d15_commit is not None else json.loads(
        (root / "timing.json").read_text(encoding="utf-8"))[0]["commit"]
    rows = timing_rows(root, cases, original)
    first = rows[cases[0][0].as_posix()]
    if d15_commit is not None:
        new_cases = [(p, c) for p, c in cases if c.model == "gin_plus"]
        rows.update(timing_rows(root / "d15", new_cases, d15_commit, d15=True))
    hours = defaultdict(float)
    gin = []
    for path, cfg in cases:
        base, commit = source(root, cfg, original, d15_commit)
        row = rows[path.as_posix()]
        if (row["mode"] != "timing" or row["config"] != vars(cfg) or row["seed"] != cfg.seeds[0]
                or any(row[field] != first[field] for field in ("gpu", "versions"))):
            raise ValueError(f"{path} 的计时身份不符")
        teacher = measured(row["teacher"], 4)
        epochs = []
        for seed in cfg.seeds:
            file = base / "teachers" / cfg.dataset / cfg.model / f"seed{seed}.json"
            read_score(file, cfg, seed, commit, d15=base != root)
            run = json.loads(file.read_text(encoding="utf-8"))
            if (any(run[k] != row[k] for k in ("gpu", "versions", "config_sha256", "archive_sha256"))
                    or not 0 < run["epochs"] <= cfg.epochs or run["epochs"] != len(run["history"])):
                raise ValueError(f"{file} 的环境、配置、数据或轮数不符")
            epochs.append(run["epochs"])
        duration = teacher * sum(epochs) / 3600
        hours[teacher_group(cfg)] += duration
        if cfg.node_task or cfg.dataset == "mnist-75" or cfg.model == "mlp":
            continue
        if cfg.plus and cfg.dataset != "cifar10-sp":
            continue
        direct = measured(row["direct_t4"], 3)
        if not math.isclose(direct / teacher, row["ratio"]):
            raise ValueError(f"{path} 的耗时倍数错误")
        seed_hours = direct * mean(epochs) / 3600
        if cfg.model == "gin":
            gin.append(duration)
        if cfg.model in ("gcn", "gin"):
            # 方案 §8，T=4 四个种子，T=8 两个种子。后者按 T=4 的两倍估算。
            hours["直接训练 GCN、GIN"] += (4 + 2 * 2) * seed_hours
        elif cfg.model == "monet":
            hours["直接训练 MoNet"] += 2 * seed_hours
        else:
            hours["直接训练 GCN+、GIN+"] += 2 * seed_hours
    # §13.1 为 3 × 4 次，未指定数据集。以两套 SP 的四种子总时长均值为代理。
    hours["三种建图的 GIN 教师"] = 3 * mean(gin)
    hours["转换与评测（沿用上限）"] = 50.0
    return dict(hours)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--d15-commit", help="按 52 份原版和 12 份 D15 重新估算")
    args = parser.parse_args()
    hours = budget(args.root, args.d15_commit)
    print("| 项目 | 预计 GPU 小时 |\n| --- | ---: |")
    for item, value in hours.items():
        print(f"| {item} | {value:.2f} |")
    print(f"| 合计 | {sum(hours.values()):.2f} |")
    print("\n独占单卡每轮训练均时乘以实际轮数，不含验证、测试和保存。"
          "三种建图按两套 SP 的 GIN 平均成本估算 12 次。"
          "直接训练沿用对应教师平均轮数，T=4 用原型实测，T=8 按两倍估计。"
          "转换与评测的 50 小时沿用方案 §13.1，尚未实测。")


if __name__ == "__main__":
    main()
