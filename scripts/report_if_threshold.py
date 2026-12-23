"""只从登记的逐次记录构造 03b 的判定与锁表清单。"""

import argparse
import json
from pathlib import Path

from attribution_io import CASES, output, read
from if_threshold_io import GROUPS, PLAN, collect, prerequisite
from gnn2snn.teachers.state import sha256


def distribution(records):
    out = {}
    for g in GROUPS:
        data = [r["locked"]["new"][g] for rec in records for r in rec["rows"]]
        hist = [sum(r["histogram"][j] for r in data) for j in range(33)]
        count = sum(hist)
        out[g] = dict(histogram=hist, count=count, first=hist[0]/count, last=hist[-1]/count,
                      floor=sum(r["floor"] for r in data)/count)
    return out


def reconstruct(root):
    commit = read(root / "check-gin.json")["commit"]
    delta = prerequisite(root, commit)
    records, first = collect(root, commit, "100")
    second = None
    if (root / "101").exists():
        if not first["verdicts"]["primary"]:
            raise ValueError("超范围的 101")
        _, second = collect(root, commit, "101")
    return dict(spec=PLAN, commit=commit, difference=delta, choices=distribution(records),
                debug=first, confirmation=second)


def show(x):
    return "通过" if x else "未通过"


def summary(a):
    lines = ["# 03b · 四步发放误差选阈值", "",
             "由 `scripts/report_if_threshold.py` 生成。只用训练图。[登记方案](../../../tasks/03b-codex-if-threshold.md)。原 G1 不改判。",
             "", f"执行提交 `{a['commit']}`。CPU 档位、阈值完全一致，新旧六项 E 最大绝对差 {a['difference']:.4g}。"]
    for phase, key in (("100", "debug"), ("101", "confirmation")):
        result = a[key]
        lines += ["", f"## 训练图种子 {phase}", ""]
        if result is None:
            lines.append("尚未运行。" if a["debug"]["verdicts"]["primary"] else "种子 100 未通过，未运行。")
            continue
        v = result["verdicts"]
        lines += [f"主判定{show(v['primary'])}。原图 R {show(v['R'])}、R* {show(v['strong'])}。"
                  f"指定入度 P1 {show(v['P1'])}，MLP 阴性对照 P2 {show(v['P2'])}。"
                  "P1、P2 按 R 判定，R* 另列。", "",
                  "R 与新逐通道比。R* 与新旧逐通道中误差较小的比，先逐格算再平均。"
                  "只看未去均值的图级输出误差，所有判定用未舍入值。", "",
                  "| 范围 | 旧入度 R | 旧随机 R | 入度 R | 随机 R | 入度 R* | 随机 R* | 校准入度 R | 校准随机 R |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for key, name in (("original", "原图 GIN"), ("specified", "指定入度 GIN"), ("mlp", "原图 MLP")):
            effects = result["families"][key]
            vals = [effects[f"{m}.{g}"] for m in ("old", "R", "R*", "cal.R") for g in GROUPS[1:]]
            lines.append(f"| {name} | " + " | ".join(f"{v:.3%}" for v in vals) + " |")
        lines += ["", "| 组合 | 旧逐通道 E | 新逐通道 E | 新入度 E | 新随机 E | 入度 R | 随机 R | 入度 R* | 随机 R* |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for cell, entry in result["cells"].items():
            scores, effect = entry["scores"], entry["effects"]
            es = [scores[f"{g}.error"] for g in ("old.channel", "new.channel", "new.degree", "new.random")]
            vals = [effect[f"{m}.{g}"] for m in ("R", "R*") for g in GROUPS[1:]]
            lines.append(f"| {cell} | " + " | ".join([f"{v:.6g}" for v in es] + [f"{v:.3%}" for v in vals]) + " |")
        lines += ["", f"CIFAR10-SP 原图新逐通道最后一处 ReLU 的相对误差 {result['last_error']:.6g}。"
                  f"单独的机制预期（小于 0.5）{show(result['mechanism'])}。"]
    lines += ["", "## 选档统计", "",
              "统计单位为一个位置、一个组、一个通道的一次选档。下限项与端点可重叠。",
              "", "| 分组 | 个数 | k=0 | k=32 | θ=0.001 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for g, name in zip(GROUPS, ("逐通道", "入度", "随机"), strict=True):
        row = a["choices"][g]
        lines.append(f"| {name} | {row['count']} | {row['first']:.3%} | {row['last']:.3%} | {row['floor']:.3%} |")
    lines += ["", "[未舍入的逐教师指标与档位分布](assessment.json)含准确率、掉点、预测一致率、"
              "去均值误差、逐层误差与偏置。[种子 100 记录](100/)含校准误差、阈值表与偏移哈希。"]
    return "\n".join(lines) + "\n"


def write(root):
    report = reconstruct(root)
    manifest = [sha256(output(root, "100", *pair)) for pair in CASES]
    for filename, row in (("published-100.json", manifest), ("assessment.json", report)):
        (root / filename).write_text(json.dumps(row, indent=2, allow_nan=False) + "\n",
                                     newline="\n", encoding="utf8")
    (root / "summary.md").write_text(summary(report), newline="\n", encoding="utf8")
    print(report["debug"]["verdicts"], report["debug"]["families"]["original"])
    if report["confirmation"] is not None:
        print(report["confirmation"]["verdicts"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=Path("results/stage1/if-threshold"))
    write(p.parse_args().root)
