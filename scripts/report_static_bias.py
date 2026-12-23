"""从 03d 公开记录重建判定与逐文件锁表清单。"""

import argparse
import json
import re
from pathlib import Path

import static_bias_io as io
from attribution_io import read


def flag(x):
    return "通过" if x else "未通过"


def reconstruct(root):
    commit = read(root / "check-0.json")["commit"]
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("执行提交不完整")
    differences = io.prerequisites(root, commit)
    rows, debug = io.collect(root, commit, "100")
    confirmation = None
    if (root / "101").exists():
        if not debug["verdicts"]["primary"]:
            raise ValueError("种子 100 未通过，不能附加 101")
        if read(root / "published-100.json") != io.manifest(root, rows):
            raise ValueError("种子 100 已发布清单变动")
        _, confirmation = io.collect(root, commit, "101")
    replay = max(z["replay_difference"] for r in rows for z in r["rows"])
    gaps = [t for r in rows for z in r["rows"] if z["cpu_gap"] for t in z["cpu_gap"].values()]
    if len(gaps) != 33:
        raise ValueError("单、双精度核验不齐")
    gpu = {k: max(x[k] for x in gaps) for k in ("beta", "offset", "error")}
    result = dict(spec=io.PLAN, commit=commit, differences=differences,
                  gpu_cpu_max=gpu, max_replay_difference=replay, debug=debug, confirmation=confirmation)
    return result, io.manifest(root, rows)


def summary(result):
    gap = result["gpu_cpu_max"]
    lines = [
        "# 任务 03d · 锁定阈值后的静态逐层纠偏", "",
        f"执行提交 `{result['commit']}`。由 `scripts/report_static_bias.py` 生成。"
        "本轮只做[登记的训练图诊断](../../../tasks/03d-codex-static-bias.md)，原 G1 未通过的记录不变。", "",
        f"三份真实教师共 33 版，CPU 两套双精度实现比较偏置、输出平移与 E，最大绝对差 "
        f"{max(result['differences'].values()):.5g}。"
        f"对应 GPU 单精度与 CPU 双精度的最大绝对差分别为 {gap['beta']:.5g}、"
        f"{gap['offset']:.5g}、{gap['error']:.5g}。两种精度的差只列出，不设事后门槛。"
        f"03b 无逐层校正的逐通道 E 重放差最大为 {result['max_replay_difference']:.5g}。"
        "种子 100 的旧 E 仍取自已发布的原始记录。", "",
        "C 为逐通道，D 为入度，R 为随机。双字母依次表示阈值与偏置的分组。"
        "主比较只用 03b 锁表的 CC、DC、RC。先在每格依次平均校准种子与教师的 E，"
        "再算降幅，最后等权平均各格。普通分母是 CC，强分母是旧 A、03b、03c 各自"
        "有无逐通道纠偏的六个逐通道 E 中的最小值。D_ch 是 CC 相对三版未纠偏逐通道最优值的降幅。"
    ]
    for phase, data in (("100", result["debug"]), ("101", result["confirmation"])):
        lines += ["", f"## 训练图种子 {phase}", ""]
        if data is None:
            lines += ["尚未运行。" if result["debug"]["verdicts"]["primary"] else "种子 100 未过，未运行。"]
            continue
        v = data["verdicts"]
        lines += [
            f"主判定{flag(v['primary'])}。原图普通比较{flag(v['R'])}，强参照{flag(v['strong'])}。"
            f"单列 P1 {flag(v['P1'])}，P2 {flag(v['P2'])}。所有判断均按未舍入值完成。", "",
            "| 范围 | 入度 R | 随机 R | 入度强参照 | 随机强参照 | 校准入度 R | 校准随机 R | D_ch |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        ]
        families = data["families"]
        names = {"original": "原图 GIN", "specified": "指定入度 GIN", "mlp": "图盲 MLP"}
        for k, title in names.items():
            r = families[k]
            vals = [r[f"{p}.{g}"] for p in ("R", "strong", "cal.R") for g in ("degree", "random")]
            lines.append(f"| {title} | " + " | ".join(f"{x:.3%}" for x in [*vals, r["D_ch"]]) + " |")
        lines += ["", "| 组合 | CC 的 E | DC 的 E | RC 的 E | 入度 R | 入度强参照 | D_ch | 最强逐通道 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
        for name, c in data["cells"].items():
            s, e = c["scores"], c["effects"]
            lines.append(f"| {name} | {s['CC.error']:.6g} | {s['DC.error']:.6g} | {s['RC.error']:.6g} | "
                         f"{e['R.degree']:.3%} | {e['strong.degree']:.3%} | {e['D_ch']:.3%} | "
                         + "、".join(c["best_channels"]) + " |")
        m = data["mechanism"]
        lines += ["", "### 机制与附加对照", "",
                  f"CIFAR10-SP 原图 GIN 的 CC 误差为 {m['error']:.6g}，"
                  f"旧 A 逐通道为 {m['old']:.6g}，只改读出为 {m['readout']:.6g}。"
                  f"相对只改读出的降幅 {m['gain_over_readout']:.3%}，下游机制联合判据{flag(m['supported'])}。"
                  f"末 ReLU 有符号相对偏置平均值 {m['signed']:.6g}，先取绝对值再平均为 "
                  f"{m['mean_absolute']:.6g}，迁移检查{flag(m['transfer'])}。"
                  f"末层池化误差扣校准平均残差后为 {m['pool']:.6g}，"
                  f"03b 参照为 {m['node_pool']:.6g}。"
                  f"D_ch 的 15% 探索预期{flag(m['exploratory'])}。", "",
                  "下表前四个降幅都相对 CC，后四项分别比较同组联合校正与只改其中一项。"
                  "分组偏置额外引入静态参数，不能用来改判主比较。", "",
                  "| 范围 | CD | CR | DD | RR | DD 对 CD | DD 对 DC | RR 对 CR | RR 对 RC |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for k, title in names.items():
            vals = [families[k][f] for f in ("R.CD", "R.CR", "R.DD", "R.RR", "DD_vs_CD", "DD_vs_DC",
                                            "RR_vs_CR", "RR_vs_RC")]
            lines.append(f"| {title} | " + " | ".join(f"{x:.3%}" for x in vals) + " |")
    lines += ["", "详见[完整判定与逐教师读数](assessment.json)、[逐次记录](100/)"
              "和[锁表清单](published-100.json)。各次准确率、掉点、预测一致率与去类别均值 E 另列，"
              "不作主判定。GIN 按度明细依次为相对误差、相对偏置、节点数、平均激活。"
              "只改读出的分支保留未校正的中间激活读数。未定义的辅助比值保留为空值。"]
    return "\n".join(lines) + "\n"


def write(root):
    result, files = reconstruct(root)
    for name, obj in (("assessment.json", result), ("published-100.json", files)):
        (root / name).write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n",
                                 encoding="utf8", newline="\n")
    (root / "summary.md").write_text(summary(result), encoding="utf8", newline="\n")
    for key in ("debug", "confirmation"):
        if result[key]:
            data = result[key]
            print(key, data["verdicts"])
            for name, r in data["families"].items():
                print(name, *(r[g] for g in ("R.degree", "R.random", "strong.degree", "strong.random", "D_ch")))
            print(data["mechanism"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path, nargs="?", default=Path("results/stage1/static-bias"))
    write(cli.parse_args().root)
