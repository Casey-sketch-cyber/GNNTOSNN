"""任务 04 正式记录的服务器核验、导出和无需数据的复算。"""

import argparse
import json
import os
import re
from pathlib import Path
from statistics import mean, median, stdev
from tempfile import NamedTemporaryFile

from direct_export import read
from direct_formal import FROZEN, REPORT, cases, check_timing, frozen
from direct_guard import check_sources, registry, sync_dir
from direct_reference import correct, flagged, teacher
from gnn2snn.direct_train.records import check_files, check_report
from gnn2snn.teachers.state import revision, sha256


def audit(case, commit, clock, rows):
    path, cfg, setting = case.path, case.cfg, case.setting
    check_timing(case, commit, clock)
    baseline, teachers = teacher(case)
    if clock["versions"] != baseline["versions"]:
        raise ValueError("与教师计时的软件版本不一致")
    for seed, rec in zip(case.seeds, rows, strict=True):
        check_report(rec, path, cfg, seed, setting, tuning=False, commit=commit)
        correct(rec["test_score"])
        if (rec["versions"] != clock["versions"]
                or any(rec["parameters"] != t["parameters"]
                       or rec["weights_sha256"] == t["weights_sha256"] for t in teachers)):
            raise ValueError("参数量、版本或独立权重不符")
    return baseline["teacher"], teachers


def verify_attempts(directory, clock):
    records = clock["rejected"] + [dict(attempt=clock["attempt"])]
    expected = {}
    for i, record in enumerate(records, 1):
        expected[f"try-{i:03}.json"] = record["attempt"]
        if "rejection" in record:
            expected[f"reject-{i:03}.json"] = record["rejection"]
    if {p.name: read(p) for p in directory.iterdir()} != expected:
        raise ValueError("计时尝试与原件不符")


def check_set(folder, pattern, paths):
    if set(folder.rglob(pattern)) != set(paths):
        raise ValueError(f"{folder.name} 中的 {pattern} 数目或路径不符")


def load_batch(plans, server=None):
    """结果顺序固定。服务器另核验全部权重、断点和单次评测凭据。"""
    if server is not None:
        commit = (server / "commit").read_text(encoding="utf8").strip()
        registry(server, FROZEN, commit)
        if commit != revision():
            raise ValueError("请在实验提交的干净副本中核验服务器原件")
        raw = [c.raw(s) for c in plans for s in c.seeds]
        check_set(server / "timing", "*.json",
                  ((server / "timing" / c.key).with_suffix(".json") for c in plans))
        check_set(server / "reports", "*.json", ((server / "reports" / k).with_suffix(".json") for k in raw))
        for name in ("test-claim.json", "checkpoint.pt", "teacher.pt"):
            check_set(server / "full", name, (server / "full" / k / name for k in raw))
        if any((server / "reports").rglob("*.tmp")):
            raise ValueError("存在未完成的评测或结果")
        timing = [read((server / "timing" / c.key).with_suffix(".json")) for c in plans]
    else:
        timing = read(REPORT / "timing.json")
        commit = timing[0]["commit"]
        check_set(REPORT / "trained", "*.json",
                  (REPORT / "trained" / c.key / f"seed{s}.json" for c in plans for s in c.seeds))
    if not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("正式提交不完整")
    batches = []
    for c, clock in zip(plans, timing, strict=True):
        records = []
        for s in c.seeds:
            file = ((server / "reports" / c.raw(s)).with_suffix(".json") if server is not None
                    else REPORT / "trained" / c.key / f"seed{s}.json")
            records.append(read(file))
        source, refs = audit(c, commit, clock, records)
        if server is not None:
            verify_attempts(server / "attempts" / c.key, clock)
            for row in records:
                check_files(server, row, c.cfg)
        batches.append((c, clock, records, source, refs))
    if len({r["weights_sha256"] for _, _, group, _, _ in batches for r in group}) != sum(
            len(c.seeds) for c in plans):
        raise ValueError("正式训练权重重复")
    return commit, batches


def metrics(rows, seconds):
    accuracy = [r["test_score"] for r in rows]
    return mean(accuracy), stdev(accuracy), mean(r["epochs"] for r in rows) * seconds / 3600


def summary(commit, batches, usage):
    lines = [
        "# 任务 04 · 直接训练的脉冲网络", "",
        f"正式训练与计时提交 `{commit}`。12 项共 32 次，各从随机权重开始。"
        "测试集每个设置和种子只评一次。每组均用[冻结的四份教师](../stage0/d15/summary.md)，"
        "其中 GIN+ 用 D15。标准档教师取末轮，强档教师和直接训练取验证精度首次最高轮。", "",
        "测试准确率为百分数，给出均值和样本标准差。n 是直接训练的种子数。"
        "差值为教师减直接训练，单位为百分点。负数表示直接训练更高。"
        "训练成本列每个种子的平均 GPU 小时，倍数用未舍入的值计算。", "",
        "| 数据集 | 网络 | T | n | 直接训练 | 教师 | 差值 | 直接训练 h | 教师 h | 倍数 | 峰值 MiB |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    timing_rows, epochs, details, low, notes = [], [], [], [], []
    total = 0.
    teacher_costs, output_rows = {}, {}
    for case, timing, rows, clock, refs in batches:
        label = case.key.as_posix()
        seed_count = len(rows)
        s = case.setting
        sec, base = timing["mean_seconds"], clock["mean_seconds"]
        a, sd, hours = metrics(rows, sec)
        b, bs, cost = metrics(refs, base)
        total += hours * seed_count
        output_rows[case.key.parent.as_posix(), s["steps"]] = rows
        for ref in refs:
            key = ref["commit"], ref["weights_file"]
            item = (ref["weights_sha256"], ref["epochs"] * base / 3600)
            if teacher_costs.setdefault(key, item) != item:
                raise ValueError("共用教师的权重或计时不一致")
        lines.append(f"| {case.cfg.dataset} | [{case.cfg.model}](trained/{label}/) | "
                     f"{s['steps']} | {seed_count} | {a:.3f} ± {sd:.3f} | "
                     f"{b:.3f} ± {bs:.3f} | {b-a:+.3f} | {hours:.4f} | {cost:.4f} | "
                     f"{hours/cost:.3f} | {timing['peak_allocated_bytes']/2**20:.1f} |")
        run_epochs = mean(r["epochs"] for r in rows)
        ref_epochs = mean(r["epochs"] for r in refs)
        ratio = run_epochs / ref_epochs
        t, u = timing["seconds"][1:], clock["seconds"][1:]
        spread = max(t)/min(t)
        if spread > 1.25:
            notes.append(f"{label} 后三轮最大与最小之比为 {spread:.3f}，超过 1.25。")
        if timing["rejected"]:
            notes.append(f"{label} 有 {len(timing['rejected'])} 次硬异常作废，原始尝试见计时记录。")
        timing_rows.append(f"| {label} | {sec:.4f} | {base:.4f} | {sec/base:.3f} | "
                           f"{run_epochs:.2f} | {ref_epochs:.2f} | {ratio:.3f} | {hours/cost:.3f} | "
                           f"{min(t)/max(u)*ratio:.3f}–{max(t)/min(u)*ratio:.3f} | {spread:.3f} |")
        epochs.append(f"| {label} | {s['kind']} | {s['factor']:g} | {s['threshold']:g} | "
                      + "、".join(f"{r['seed']} / {r['epochs']} / {r['selected_epoch']}" for r in rows) + " |")
        for r in rows:
            if len(r["history"]) < 2:
                raise ValueError("没有去预热后的训练轮次")
            middle = median(h["train_seconds"] for h in r["history"][1:])
            flags = []
            if middle < sec:
                flags.append("中位数较快")
            if not case.cfg.plus:
                if r["elapsed_seconds"] >= 12*3600:
                    flags.append("达到 12 小时")
                if r["epochs"] == case.cfg.epochs:
                    flags.append("达到标准档轮数上限")
            elif r["epochs"] == 200:
                flags.append("计划 200 轮")
            details.append(f"| [{label} / {r['seed']}](trained/{label}/seed{r['seed']}.json) | "
                           f"{middle:.4f} | {r['elapsed_seconds']/3600:.3f} | "
                           f"{'、'.join(flags) or '无'} |")
        if flagged(rows, refs):
            v = mean(item["val_score"] for item in refs)
            for x in rows:
                low.append(f"| {label} / {x['seed']} | {v:.3f} | {x['val_score']:.2f} | "
                           f"{v-x['val_score']:+.3f} | {b:.3f} | {x['test_score']:.2f} | "
                           f"{b-x['test_score']:+.3f} |")
    if len(teacher_costs) != 32 or len(batches) != 12 or len(details) != 32:
        raise ValueError("需要 12 个设置、32 次正式训练与 32 份互异教师")
    teacher_total = sum(v[1] for v in teacher_costs.values())
    lines += ["", "## 同一网络的步数", "",
              "八步只训练 41、95。并列四步全部种子及相同两编号的均值。"
              "最后一列为两编号均值的八步减四步。同编号不构成统计配对，不据此判断因果。", "",
              "| 数据集和网络 | 四步全部 | 四步 41、95 | 八步 41、95 | 差值（百分点） |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for key in sorted(k for k, steps in output_rows if steps == 8):
        a, b = output_rows[key, 4], output_rows[key, 8]
        subset = [r for r in a if r["seed"] in (41, 95)]
        if any([x["seed"] for x in items] != [41, 95] for items in (subset, b)):
            raise ValueError("步数比较缺少相同两编号")
        x, y, z = (mean(r["test_score"] for r in items) for items in (a, subset, b))
        lines.append(f"| {key} | {x:.3f} | {y:.3f} | {z:.3f} | {z-y:+.3f} |")
    lines += ["", "## 计时和成本", "",
              "[直接训练计时](timing.json)、[原版教师计时](../stage0/timing.json)和"
              "[D15 计时](../stage0/d15/timing.json)均取 RTX 6000D 四轮中的后三轮。"
              "峰值为后三轮最大已分配显存。成本按独占训练秒数乘实际轮数，不计验证、保存、测试和调参。"
              "总倍数等于每轮比乘平均轮数比。敏感范围用直接最短轮除以教师最长轮和相反组合，"
              "分别乘轮数比。仅描述这几轮的波动，若未稳定，下限也可能偏高。最后一列仅用直接训练后三轮。", "",
              "| 设置 | 直接秒/轮 | 教师秒/轮 | 每轮比 | 直接平均轮 | 教师平均轮 | 轮数比 | 总倍数 | 敏感范围 | 最大/最小 |",
              "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
              *timing_rows, "", *([*notes, ""] if notes else ["没有超过 1.25 的最大值与最小值之比或作废尝试。", ""]),
              f"直接训练 32 次合计 {total:.3f} GPU 小时。四步和八步共用教师，"
              f"去重后 32 份教师共 {teacher_total:.3f} GPU 小时。两边任务构成不同，仅按表内同一组合比较成本。", "",
              "## 选轮与运行时间", "",
              "| 设置 | 神经元 | 学习率倍数 | 阈值 | 种子 / 总轮 / 选中轮 |",
              "| --- | --- | ---: | ---: | --- |", *epochs, "",
              "下表的中位数取正式训练去首轮后的训练秒数，可能与其他任务共享该卡。"
              "若中位数低于独占计时均值，独占成本可能偏高。墙钟时间包含训练与验证，取各轮实际累计时间，"
              "不含中断和轮末断点写入时间。标准档单列 12 小时和 1,000 轮上限，强档计划为 200 轮。", "",
              "| 设置 / 种子 | 中位秒/轮 | 墙钟 h | 备注 |", "| --- | ---: | ---: | --- |", *details, "",
              "## 调参与检查", "",
              f"[调参](tuning.json)另计 {usage['candidates']} 个候选、{usage['epochs']} 轮。"
              f"[同卡区间合并](tuning-time.json)后约 {usage['occupied_seconds']/3600:.3f} 卡小时，"
              f"按独占 IF 每轮速度折合 {usage['if_equivalent_seconds']/3600:.3f} GPU 小时。"
              "前者含共享与等待，后者没有另测 LIF。详见[复现说明](../../docs/DIRECT.md)。", "",
              "按 [04b](../../tasks/04b-codex-direct-integrity.md) 核对种子、参数量、学习率序列、停止条件、"
              "首次最佳轮、训练记录、断点、权重与单次评测凭据。"
              "若直接训练的均值或单个种子落后四份教师均值至少 5 点，列出该设置全部种子。"
              "差值均为教师均值减直接训练。检查差距在验证时是否已出现，不用这些结果调参。", ""]
    if low:
        lines += ["| 设置 / 种子 | 教师验证 | 直接验证 | 验证差值 | 教师测试 | 直接测试 | 测试差值 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |", *low]
    else:
        lines.append("没有触发这一标记的设置。")
    return "\n".join(lines) + "\n"


def publish(path, payload):
    """先核验整批，不覆盖已有的不同原件。临时文件与目标同目录。"""
    if path.exists():
        if path.read_bytes() != payload:
            raise FileExistsError(f"已有内容不同的文件 {path}")
        return
    path.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as out:
        tmp = Path(out.name)
        out.write(payload)
        out.flush()
        os.fsync(out.fileno())
    try:
        os.link(tmp, path)
        sync_dir(path.parent)
    finally:
        tmp.unlink(missing_ok=True)


def output(commit, batches, usage, *, server=False, check=False):
    result = summary(commit, batches, usage)
    files = {REPORT / "summary.md": result.encode()}
    if server:
        data = {REPORT / "timing.json": [item[1] for item in batches]}
        for case, _, rows, _, _ in batches:
            for row in rows:
                data[REPORT / "trained" / case.key / f"seed{row['seed']}.json"] = row
        files.update({p: (json.dumps(x, indent=2, allow_nan=False) + "\n").encode()
                      for p, x in data.items()})
    for p, payload in files.items():
        if p.exists() or check:
            old = p.read_bytes()
            if (old.replace(b"\r\n", b"\n") if p.suffix == ".md" else old) != payload:
                raise ValueError(f"内容不一致 {p}")
    if not check:
        for p, payload in files.items():
            if not p.exists():
                publish(p, payload)
    return sha256(REPORT / "summary.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, help="服务器原件目录，完整核验后导出")
    parser.add_argument("--check", action="store_true", help="只校验，不写文件")
    args = parser.parse_args()
    if args.check and args.server is not None:
        parser.error("仅检查公开记录时不使用 --server")
    check_sources()
    commit, batches = load_batch(cases(), args.server)
    digest = output(commit, batches, frozen(), server=args.server is not None, check=args.check)
    print(commit, len(batches), sum(len(z[2]) for z in batches), digest)


if __name__ == "__main__":
    main()
