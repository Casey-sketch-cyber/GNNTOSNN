"""从逐次记录独立重建调试判定与可进入的验证任务，不持有数据集对象。"""
import argparse
import json
from pathlib import Path

from attribution_io import CASES, C2_CASES, SPEC, collect, prerequisites, read
from gnn2snn.attribution_gate import enabled_by, requested


def scope(c2, verdicts):
    enabled = enabled_by(verdicts)
    if c2:
        return list(range(len(C2_CASES))) if enabled else []
    return [i for i, (cell, _) in enumerate(CASES) if requested(cell, enabled)]


def report(root, debug_only=False):
    commit = read(root / "check-gin.json")["commit"]
    checks = prerequisites(root, commit)
    result = dict(spec=SPEC, commit=commit,
                  differences={k: v["max_difference"] for k, v in checks.items()})
    for prefix in ("", "c2-"):
        key, val = prefix+"debug", prefix+"validation"
        _, info = collect(root, commit, key)
        info["release"] = scope(bool(prefix), info["verdicts"])
        result[key] = info
        if not info["release"] and list((root/val).rglob("*.json")):
            raise ValueError("未获准的验证结果")
        if not debug_only:
            result[val] = collect(root, commit, val, enabled_by(info["verdicts"]))[1] if (
                info["release"]) else None
    return result


def summary(result):
    def label(value):
        return {True: "通过", False: "未通过", None: "未定"}[value]

    def pct(x):
        return "—" if x is None else f"{100*x:.3f}%"

    lines = ["# 阶段 1 归因记录", "",
             "本轮只检验[任务 03a](../../../tasks/03a-codex-stage1-attribution.md)的归因读数。"
             "[原 G1、P1、C2](../g1.json)仍未通过。下表由[未舍入的数值](assessment.json)生成。",
             "", f"运行提交 `{result['commit']}`。独立实现的最大绝对差为 "
             f"GIN {result['differences']['check-gin']:.3g}、GIN+ {result['differences']['check-plus']:.3g}。", ""]
    for phase, title in (("debug", "训练调试"), ("validation", "获准的验证")):
        lines.extend([f"## {title}", ""])
        part = result[phase]
        if part:
            names = dict(concentration="甲 · 后两块集中", masking="乙 · 掩盖收益",
                         upstream="丙 · 上游敏感")
            lines.extend(["，".join(names[k]+label(v) for k, v in part["verdicts"].items())+"。", ""])
            fields = ["DB", "DC", "DQ", "RA.degree", "RB.degree", "RB.random", "RQ.degree", "RQ.random"]
            lines.extend(["| 图 | D(B) | D(C) | D(Q) | A 入度 | B 入度 | B 随机 | Q 入度 | Q 随机 |",
                          "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
            for key, label_text in (("original", "原图"), ("specified", "指定入度"), ("mlp", "MLP")):
                if key in part["families"]:
                    values = part["families"][key]
                    lines.append("| " + label_text + " | " + " | ".join(pct(values.get(k)) for k in fields) + " |")
            lines.extend(["", "A、B、Q 的入度和随机列是同干预内相对逐通道的降幅。"
                           "未获准或不适用的列用破折号表示。逐格、逐教师和末层数值见判定记录。", ""])
        else:
            lines.extend(["没有获准的 T=4 项目。", ""])
        item = result["c2-"+phase]
        if item:
            names = dict(long="长步数", late="后两块")
            lines.extend(["C2 数值排错中，" + "，".join(names[k]+label(v)
                          for k, v in item["verdicts"].items()) + "。", ""])
        else:
            lines.extend(["没有获准的 C2 项目。", ""])
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path("results/stage1/attribution"))
    parser.add_argument("--debug-only", action="store_true")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    if args.write and args.debug_only:
        parser.error("正式导出须包含所有已放行的验证结果")
    result = report(args.root, args.debug_only)
    if args.write:
        (args.root / "assessment.json").write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n", encoding="utf8")
        (args.root / "summary.md").write_text(summary(result), encoding="utf8")
    for name in ("debug", "c2-debug", "validation", "c2-validation"):
        info = result.get(name)
        if info:
            print(name, info["verdicts"], "放行编号", info.get("release", []))
            print(info.get("families", info.get("checks")))
