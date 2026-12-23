"""03c 从原始记录核对执行范围、旧表身份和图级读数，生成清单、判定和摘要。"""

import argparse
import json
from pathlib import Path

from attribution_io import CASES, output, read
from pool_threshold_io import PLAN, collect, prerequisites
from report_if_threshold import distribution, show
from gnn2snn.convert.attribution import GROUPS, LAST
from gnn2snn.pool_threshold_gate import METHODS
from gnn2snn.teachers.state import sha256


def reconstruct(root):
    commit = read(root / "check-0.json")["commit"]
    diffs = prerequisites(root, commit)
    rows, debug = collect(root, commit, "100")
    confirm = None
    if (root / "101").exists():
        if not debug["verdicts"]["primary"]:
            raise ValueError("100 未通过，拒绝在报告中纳入 101")
        _, confirm = collect(root, commit, "101")
    replay = {m: max(r["replay_difference"][m] for row in rows for r in row["rows"])
              for m in ("old", "node")}
    return dict(spec=PLAN, commit=commit, differences=diffs, max_replay_difference=replay,
                choices=distribution(rows), debug=debug, confirmation=confirm)


def summary(a):
    replay = a["max_replay_difference"]
    lines = ["# 任务 03c · 图读出位置的联合选档", "",
             "由 `scripts/report_pool_threshold.py` 生成，见[事先登记](../../../tasks/03c-codex-pool-threshold.md)。"
             "仅用训练图，原 G1 保持未通过。", "",
             f"执行提交 `{a['commit']}`。三份 CPU 双精度核验的档位和阈值一致，"
             f"九项输出误差的最大绝对差 {max(a['differences'].values()):.5g}。"
             f"旧 A、03b 逐通道在训练图重放 E 与原记录最大绝对差为 {replay['old']:.5g}、"
             f"{replay['node']:.5g}，主判定保留已公布的旧读数。", "",
             "R 的分母为本轮逐通道。另对旧 A、03b、本轮三版逐通道每格取误差较小者，计算 `R**`。"
             "先平均每格误差，再算比值，最后等权平均各格。所有判定在舍入前完成。"]
    for phase, key in (("100", "debug"), ("101", "confirmation")):
        data = a[key]
        lines += ["", f"## 训练图种子 {phase}", ""]
        if data is None:
            lines.append("尚未运行。" if a["debug"]["verdicts"]["primary"] else "种子 100 未过，未运行。")
            continue
        f = data["verdicts"]
        lines += [f"主判定{show(f['primary'])}，原图 R {show(f['R'])}，强参照{show(f['strong'])}。"
                  f"按 R 单列的 P1 {show(f['P1'])}，P2 {show(f['P2'])}。", "",
                  "| 范围 | 入度 R | 随机 R | 入度 `R**` | 随机 `R**` | 校准入度 R | 校准随机 R |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for family, label in (("original", "原图 GIN"), ("specified", "指定入度 GIN"), ("mlp", "MLP")):
            e = data["families"][family]
            values = [e[f"{m}.{g}"] for m in ("R", "R**", "cal.R") for g in GROUPS[1:]]
            lines.append(f"| {label} | " + " | ".join(f"{v:.3%}" for v in values) + " |")
        lines += ["", "| 格子 | 旧 A 通道 E | 03b 通道 E | 本轮通道 E | 本轮入度 E | 本轮随机 E | 入度 R | 入度 `R**` |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for cell, result in data["cells"].items():
            s, e = result["scores"], result["effects"]
            values = [s[f"{k}.error"] for k in ("old.channel", "node.channel", "new.channel",
                                                "new.degree", "new.random")]
            lines.append(f"| {cell} | " + " | ".join(f"{x:.6g}" for x in values)
                         + f" | {e['R.degree']:.3%} | {e['R**.degree']:.3%} |")
        m = data["mechanism"]
        lines += ["", "### 机制读数", "",
                  f"CIFAR10-SP 原图 GIN 逐通道末 ReLU 相对偏置的平均值 {m['signed']:.6g}，"
                  f"先取绝对值再平均为 {m['mean_absolute']:.6g}。"
                  f"本轮 E 为 {m['error']:.6g}，旧 A 为 {m['old']:.6g}。机制预期{show(m['supported'])}。", "",
                  "下表是两个原图 GIN 逐通道末 ReLU 的图级激活相对误差。"
                  "右列先扣除对应 256 张校准图的平均残差，分母仍是教师原池化能量。", "",
                  "| 数据集 | 版本 | 未校正 | 扣校准图均值 |", "| --- | --- | ---: | ---: |"]
        for name in ("mnist-sp", "cifar10-sp"):
            s = data["cells"][name+"/gin"]["scores"]
            for method, tag in zip(METHODS, ("旧 A", "03b", "本轮"), strict=True):
                k = f"pool.{method}.{LAST}."
                lines.append(f"| {name} | {tag} | {s[k+'raw']:.6g} | {s[k+'corrected']:.6g} |")
    lines += ["", "## 本轮选档", "",
              "| 分组 | 档位总数 | k=0 | k=32 | θ=0.001 |", "| --- | ---: | ---: | ---: | ---: |"]
    for g, label in zip(GROUPS, ("逐通道", "入度", "随机"), strict=True):
        t = a["choices"][g]
        lines.append(f"| {label} | {t['count']} | {t['first']:.3%} | {t['last']:.3%} | {t['floor']:.3%} |")
    lines += ["", "统计包括复用的前缀。θ 下限可与端点重叠。"
              "见[各格、逐教师、逐层及每个改动位置的未舍入值](assessment.json)、"
              "[逐次记录](100/)和[文件哈希清单](published-100.json)。"]
    return "\n".join(lines)+"\n"


def write(root):
    a = reconstruct(root)
    manifest = [sha256(output(root, "100", *case)) for case in CASES]
    for filename, row in (("assessment.json", a), ("published-100.json", manifest)):
        (root / filename).write_text(json.dumps(row, indent=2, allow_nan=False)+"\n",
                                     encoding="utf8", newline="\n")
    (root/"summary.md").write_text(summary(a), encoding="utf8", newline="\n")
    for key in ("debug", "confirmation"):
        if a[key] is not None:
            print(key, a[key]["verdicts"], a[key]["families"]["original"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", nargs="?", type=Path, default=Path("results/stage1/pool-threshold"))
    write(cli.parse_args().root)
