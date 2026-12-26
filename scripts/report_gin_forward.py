"""用已封存的前向功能核验 JSON 生成逐权重摘要，不需要模型文件。"""
import argparse
import hashlib
from pathlib import Path

from direct_export import read
from gin_fair import EVIDENCE
from gin_mech_forward import LOCK, PLAN, RUN, differs
from gin_mechanism import REPORT, cases
from gin_mech_gate import FAILED
from gin_study import content_hash
from gnn2snn.teachers.state import sha256

AUDIT = "259d48424e6644df9f82a8d9d074bbff97c65a2d"


def describe(check, key, n_sites, batch):
    block = check[key]
    layers = block["layers"]
    order = block["order"]
    per_batch = check["varying_input_batches"]
    if (len(order) != n_sites or len(set(order)) != n_sites or set(order) != set(layers)
            or set(order) != set(per_batch) or order != check["same"]["order"]
            or any(len(m) != 512//batch for m in per_batch.values())):
        raise ValueError("激活位置或批次不符")
    first = next((s for s in order if layers[s]["unequal"]), None)
    count = sum(t["n"] for t in layers.values())
    diff = sum(t["unequal"] for t in layers.values())
    if (first != block["first"] or count <= 0 or any(
            not 0 <= t["unequal"] <= t["n"] or (t["unequal"] == 0) != (t["boundary"] is None)
            or (t["unequal"] == 0) != (t["max_abs"] == 0) for t in layers.values())):
        raise ValueError("不等计数、边界或首差位置错误")
    return count, diff, first


def markdown(root, proof):
    meta = read(root / "registration.json")
    seal = read(root / "seal.json")
    data = read(EVIDENCE)
    if (proof["commit"] != AUDIT or proof["plan_commit"] != LOCK or proof["training_commit"] != RUN
            or data["versions"] != proof["versions"]
            or {r["file"] for r in data["splits"] if r["split"] == "train"} != {proof["training_input"]}
            or proof["graphs"] != 512 or proof["threads"] != 1 or meta["commit"] != RUN
            or seal["registration"] != content_hash(meta)
            or seal["archive_commit"] != AUDIT or seal["status"] != "sealed_with_quarantine"
            or set(seal["quarantine"]) != {FAILED}
            or proof["plan"] != hashlib.sha256(PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            or any(sha256(root / f"{k}.json") != proof[k] for k in ("seal", "registration", "anchors"))):
        raise ValueError("功能核验与封存文件错配")
    wanted = {c.key: c for c in cases() if c.variant in ("grid", "rate")}
    if set(wanted) != set(proof["records"]) or set(wanted) != set(proof["weights"]):
        raise ValueError("功能核验需覆盖 22 份")
    table = ["# 同权重前向核验", "",
             "[主清单](seal.json)含一项标准 GIN 核验失败，第 3 项主检验不可判定。"
             "这里的 22 项均通过原核验，未使用被隔离的那一项。服务器核实权重和断点，"
             "离线只核对已封存的指纹与统计记录。", "",
             "按[补充方案](../../tasks/04f-forward-audit.md)取相同的 512 张训练图。无标签、无准确率。"
             "每份权重各跑九档和回灌网络。首项在每处激活共用九档侧输入，次项让两个网络各自逐层传递。"
             "分母为全部激活位置的输出元素总数。不同预测只统计最高分对应类别不相同的图。", "",
             "FP32 的任何激活或分数不等都会触发同权重 FP64 核验。"
             "跨时变化列为回灌前有批次出现输入不恒定的位置数。"
             "各位置的最大差及九档侧边界距离见[完整记录](forward.json)。"
             "首差之后的边界距离还会受上游偏差影响。", "",
             "| 权重 | 精度 | 元素总数 | 同输入不等 | 逐层不等 | 逐层首差 | 跨时变化 | 分数最大差 | 均方根差 | 不同预测 |",
             "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: |"]
    for key, c in wanted.items():
        row = proof["records"][key]
        original = read(root / "training" / (key+".json"))
        batch = c.config().batch_size
        sites = 8 if c.family == "gin" else 21
        if (row["batch_size"] != batch or row["theta"] != c.params.threshold
                or seal["files"][key]["status"] != "verified" or key in seal["quarantine"]
                or content_hash(original) != seal["files"][key]["training"]
                or original["weights_sha256"] != proof["weights"][key]
                or differs(row["fp32"]) != (row["fp64"] is not None)):
            raise ValueError("权重或双精度复测错配")
        for label in ("fp32", "fp64"):
            check = row[label]
            if check is None:
                continue
            n, same, _ = describe(check, "same", sites, batch)
            m, seq, first = describe(check, "cascade", sites, batch)
            if (n != m or check["graphs"] != 512 or not 0 <= check["different_predictions"] <= 512
                    or not 0 <= check["rms"] <= check["max_abs"] + 1e-15):
                raise ValueError("核验输入数或分数差错误")
            varying = sum(any(x) for x in check["varying_input_batches"].values())
            table.append(f"| {key} | {label.upper()} | {n:,} | {same:,} | {seq:,} | {first or '无'} "
                         f"| {varying} | {check['max_abs']:.5g} | {check['rms']:.5g} "
                         f"| {check['different_predictions']} |")
    return "\n".join(table)+"\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=REPORT)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    out = args.root / "forward.md"
    report = markdown(args.root, read(args.root / "forward.json"))
    if not args.check:
        with out.open("x", encoding="utf8", newline="\n") as file:
            file.write(report)
    elif out.read_text(encoding="utf8") != report:
        raise ValueError("前向摘要复算不一致")


if __name__ == "__main__":
    main()
