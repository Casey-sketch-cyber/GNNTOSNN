"""04g 离线复核。只在两次封存都存在时引入 04f 原锚点的首次位图及固定复测。"""
import argparse
import json
import statistics
from pathlib import Path

import gin_mech_quarantine as quarantine
import gin_mech_run as prior
import numpy as np
from direct_export import read
from gin_mech_gate import FAILED
from gin_mech_stats import analytic
from gin_mechanism import REPORT as PRIOR
from gin_study import CONFIRM, content_hash, validation_count
from gin_transfer import REPORT, jobs, sites
from gin_transfer_run import inventory
from gin_transfer_stats import calculate, overall
from report_gin_mechanism import ARCHIVE, activity_table, grouped_inputs
from report_gin_mechanism import RUN as OLD_RUN

RUN = "3c00cba9ac9916bb462387f94f2f2c2fa65d89d5"
# 取自登记前两份服务器副本的核对记录（docs/GIN-TRANSFER.md，提交 192b8a0）。
# 读取本机 JSON 时不能仅用登记自身的初值重新生成登记。
MATRIX = "a909919aad30090489d6f66496aaf00aa7410e9e5961b9bf2d08d6a97b890bbb"
ARMS = {"a": "原普通 A", "s": "原脉冲 S", "anorm": "新普通 A′", "snorm": "新脉冲 S′"}
LABELS = ("脉冲自身增益 S′−S", "增益差 (S′−S)−(A′−A)", "对原普通 S′−A", "对新普通 S′−A′")
DIRECTIONS = {"supported": "支持", "behind": "上界低于零", "below": "低于门槛", "unclear": "未定"}
GOAL = {"both": "在本次验证中可靠超过两个普通版",
        "excluded": "排除同时领先两个普通版各至少 1 点",
        "unclear": "未能确认同时超过两个普通版"}
LOCATIONS = {"first": "首块发送门", "later": "后四块发送门（已有前置归一化）",
             "message": "块内第一处", "output": "卷积输出", "ff": "前馈内部",
             "head": "图级分类头（未加）"}


def combined(root, previous):
    # 检查封存文件存在后，才允许读任一端的分数。
    seals = [folder / "seal.json" for folder in (root, previous)]
    if any(not p.is_file() or p.is_symlink() for p in seals):
        raise ValueError("两项任务需分别封存")
    reg, old = [read(folder / "registration.json") for folder in (root, previous)]
    if (reg["commit"] != RUN or old["commit"] != OLD_RUN
            or old != prior.metadata(OLD_RUN, old["budget"], old["card"])):
        raise ValueError("迁移或机制执行版本不符")
    if content_hash(reg["matrix"]) != MATRIX:
        raise ValueError("初值矩阵与事前服务器核对记录不符")
    sealed, fresh = inventory(root, reg)
    if sealed != read(seals[0]):
        raise ValueError("迁移封存错误")
    old_rows = quarantine.checked(previous, old, ARCHIVE)
    previous_seal = read(seals[1])
    anchors = {k for k, (c, _, _) in old_rows.items() if c.old}
    if (set(previous_seal["quarantine"]) != {FAILED} or len(anchors) != 22 or FAILED in anchors
            or any(previous_seal["files"][k]["status"] != "verified" for k in anchors)):
        raise ValueError("原锚点未全部通过核验")
    prior.verify_anchors(previous, old)
    items = {}
    for c in jobs().values():
        anchor = c.anchor.key
        old_case, row, rec = old_rows[anchor]
        if (anchor not in anchors or old_case != c.anchor
                or content_hash(row) != reg["matrix"][c.key]["anchor"]):
            raise ValueError("原锚点与登记不符")
        items[anchor] = old_case, row, rec
    if len(items) != 10 or len(fresh) != 10 or set(items) & set(fresh):
        raise ValueError("两侧清单不齐")
    return {**items, **fresh}


def location(name):
    base = name.removesuffix(".activation")
    if base == "head.1":
        return "head"
    if base.endswith(".conv.gate"):
        return "first" if base.startswith("blocks.0.") else "later"
    if base not in sites():
        raise ValueError("未登记的激活位置")
    if base.endswith(".ff.1"):
        return "ff"
    return "output" if base.endswith(".act.0") else "message"


def reached(history, target):
    for end in range(5, len(history)+1):
        batch = history[end-5:end]
        if sum(round(z["train_score"]*450) for z in batch) >= target*450*len(batch):
            return dict(epoch=end, val=statistics.mean(z["val_score"] for z in batch))
    return None


def totals(items):
    fresh = [row for c, row, rec in items.values() if not c.old]
    periods = {}
    for c, row, rec in items.values():
        if not c.old:
            for card, start, end in row["windows"]:
                periods.setdefault(card, []).append((start, end))
            periods[rec["card"]].append((rec["start_ns"], rec["end_ns"]))
    durations = {}
    for card, times in periods.items():
        length = last = 0
        for start, end in sorted(times):
            length += max(0, end-max(last, start))
            last = max(end, last)
        durations[str(card)] = length/3.6e12
    return dict(new=len(fresh), epochs=sum(r["epochs"] for r in fresh),
                process_hours=sum(r["elapsed_seconds"] for r in fresh)/3600,
                active_hours=durations)


def compute(items):
    groups, hits, trains, official, bounds = [d["plus"] for d in grouped_inputs(items)]
    if (set(groups) != set(ARMS) or any(len(g["keys"]) != 5 for g in groups.values())
            or [sum(official[k]) for k in ("a", "s")] != [17607, 16883]):
        raise ValueError("强档验证锚点或对照矩阵不符")
    tests = calculate(hits, trains, official, bounds)
    observations = {}
    for key, (c, row, rec) in items.items():
        ref = validation_count(row["val_score"])
        lo, hi = bounds[c.variant]
        idx = CONFIRM["plus"].index(c.seed)
        passes = rec["replay"]["passes"] if rec["replay"] else []
        h = row["history"]
        observations[key] = dict(seed=c.seed, arm=c.variant, selected=row["selected_epoch"],
                                 val=ref/50, train=rec["train"]["correct"]/450,
                                 val10=statistics.mean(z["val_score"] for z in h[-10:]),
                                 reached={str(t): reached(h, t) for t in (70, 72)},
                                 first_difference=rec["val"]["correct"]-ref,
                                 rechecks=[step["correct"]-ref for step in passes],
                                 disputed=int((lo[idx] != hi[idx]).sum()))
    scores = {k: np.asarray(official[k])/50 for k in ("a", "anorm")}
    gain_a = (sum(official["anorm"])-sum(official["a"]))/250
    _, paired = analytic(gain_a, scores, {"anorm": 1, "a": -1})
    return dict(commit=RUN, anchor_collection=OLD_RUN, totals=totals(items), groups=groups,
                ordinary_gain=gain_a, ordinary_paired95=paired["nominal"],
                goal=overall(tests), tests=tests, observations=observations,
                activity=activity_table(items, location)["plus"])

def ci(interval):
    return f"[{interval[0]:+.3f}, {interval[1]:+.3f}]"


def describe_leads(tests):
    passages = []
    for test, label in zip(tests[2:], ("原普通版", "新普通版"), strict=True):
        delta, verdict = test["delta"], test["verdict"]
        if verdict == "supported":
            phrase = f"可靠领先 {delta:.3f} 点"
        elif verdict == "behind":
            phrase = f"落后 {abs(delta):.3f} 点，两个校正上界均低于零"
        elif delta > 0:
            phrase = f"仅均值领先 {delta:.3f} 点，未达到可靠领先要求"
        elif delta < 0:
            phrase = f"均值低 {abs(delta):.3f} 点"
        else:
            phrase = "均值持平"
        passages.append(f"新脉冲版相对{label}{phrase}。")
    return "".join(passages)


def markdown(data):
    t, g, tests = data["totals"], data["groups"], data["tests"]
    verdict = GOAL[data["goal"]]
    note = ("新普通版下降，增益差中包含这一降幅，不能全算作脉冲版自身进步。"
            if data["ordinary_gain"] < 0 else "新普通版没有出现均值下降。")
    body = [
        "# 节点激活前归一化能否帮助脉冲 GIN+ 反超", "",
        f"**{verdict}。** [预设规则](../../tasks/04g-codex-gin-transfer.md)只用 CIFAR10-SP 训练和验证。"
        "没有使用测试图。所有百分数是五个训练编号的平均值，分差按未舍入值计算，单位为百分点。",
        "", describe_leads(tests), "",
        "[04f 的隔离记录](../../tasks/04f-isolation.md)来自标准 GIN，固定复核未通过。"
        "按[交接附则](../../tasks/04g-handover.md)，145 份核心对照通过、1 份失败保留。"
        "本次用到的 10 份原 GIN+ 锚点均通过核验，和该失败项没有重叠。"
        "离线复算使用封存的记录与指纹，原权重和断点只在服务器核实。",
        "", "| 方案 | 最佳验证 ± 样本标准差 | 同权重训练 | 训练减验证 | 训练交叉熵 | 验证交叉熵 | 末 10 轮验证 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k, label in ARMS.items():
        x = g[k]
        body.append(f"| {label} | {x['val']:.3f}% ± {x['sd']:.3f} | {x['train']:.3f}% "
                    f"| {x['gap']:+.3f} | {x['tr_ce']:.4f} | {x['va_ce']:.4f} | {x['val10']:.3f}% |")
    body.extend(["", f"普通版自身增益 A′−A 为 {data['ordinary_gain']:+.3f} 点，"
                 f"按训练编号配对的未校正 95% 区间为 {ci(data['ordinary_paired95'])}。{note}",
                 "", "## 四项预设对照", "",
                 "| 有向对比 | 效应 | 门槛 | Welch 98.75% | 编号和图配对 98.75% | 最终 |",
                 "| --- | ---: | ---: | --- | --- | --- |"])
    for label, r in zip(LABELS, tests, strict=True):
        outcome = ("落后于该普通版" if r["index"] in (3, 4) and r["verdict"] == "behind"
                   else DIRECTIONS[r["verdict"]])
        body.append(f"| {label} | {r['delta']:+.3f} | {r['cut']:.3f} | {ci(r['welch']['adjusted'])} "
                    f"| {ci(r['crossed']['adjusted'])} | {outcome} |")
    body.extend(["", "支持要求效应达到实用门槛且两个校正下界均高于零，增益差还要求脉冲自身增益达到 1.448 点。"
                 "对两个普通版均获支持才称验证可靠反超。区间下界无需达到实用门槛。"
                 "未定不能当成等效或普遍无效。", "",
                 "| 项 | Welch 95% | 编号和图配对 95% | 仅编号 t 95% | 仅编号 t 98.75% |",
                 "| --- | --- | --- | --- | --- |"])
    for r in tests:
        body.append(f"| {r['index']} | {ci(r['welch']['nominal'])} | {ci(r['crossed']['nominal'])} "
                    f"| {ci(r['paired']['nominal'])} | {ci(r['paired']['adjusted'])} |")
    body.extend(["", "## 数值与失训检查", "",
                 "原点值取训练登记，配对重抽使用首次位图。[数值保护](../../tasks/04f-numerics.md)分别评估"
                 "逐图包络和统一 ±1 张变化。脉冲自身增益下限仅用于第 2 项，指保护范围的低端，"
                 "与置信下界含义不同。涉及疑似失训的项记未定。原始区间及保护细节见[复算记录](summary.json)。",
                 "", "| 项 | 首测减登记 | 原判 | 保护 | 效应范围 | 脉冲自身增益下限 | Welch 校正 | 配对重抽校正 | 涉及失训 | 保护判定 |",
                 "| --- | ---: | --- | --- | --- | ---: | --- | --- | --- | --- |"])
    for r in tests:
        for name, label in (("envelope", "逐图包络"), ("uniform", "每份 ±1 张")):
            p = r["sensitivity"][name]
            gain = "不适用" if p["gain"] is None else f"{p['gain']:+.3f}"
            body.append(f"| {r['index']} | {r['first_probe_delta']-r['delta']:+.4f} "
                        f"| {DIRECTIONS[r['initial_verdict']]} | {label} | {ci(p['range'])} | {gain} "
                        f"| {ci(p['welch'])} | {ci(p['crossed'])} | "
                        f"{'、'.join(ARMS[k] for k in p['flagged']) or '无'} | {DIRECTIONS[p['verdict']]} |")
    body.extend(["", "## 每份训练和配对曲线", "",
                 "末两列先找最近连续 5 轮在线训练均分首次达到目标的轮次，再列同一窗口的验证均分。"
                 "时点、优化器状态和超出目标的幅度可能不同。训练列用最佳权重统一评估。",
                 "", "| 训练记录 | 体检 | 最佳轮 | 验证 | 同权重训练 | 末 10 轮验证 | 首测差（张） | 70% | 72% |",
                 "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"])
    extra = []
    for k, label in ARMS.items():
        for key in g[k]["keys"]:
            row = data["observations"][key]
            old = k in ("a", "s")
            base = "../gin-mechanism/" if old else ""
            source = (f"../gin-verify/fair/training/plus-{k}-{'00' if k=='a' else '07'}-"
                      f"s{row['seed']}-T{0 if k=='a' else 8}.json" if old else f"training/{key}.json")
            cols = []
            for metric in row["reached"].values():
                cols.append("未达到" if metric is None else f"轮 {metric['epoch']}，{metric['val']:.3f}%")
            body.append(f"| [{label} {row['seed']}]({source}) | [记录]({base}probes/{key}.json) "
                        f"| {row['selected']} | {row['val']:.3f}% | {row['train']:.3f}% | {row['val10']:.3f}% "
                        f"| {row['first_difference']:+d} | {cols[0]} | {cols[1]} |")
            if row["rechecks"]:
                extra.append(f"- [{key}]({base}replays/{key}.json) 的 10 遍相对登记的差为 "
                             + "、".join(str(z) for z in row["rechecks"])
                             + f" 张，首测加复测涉及 {row['disputed']} 张对错变化的图。")
    body.extend(["", *(extra or ["这 20 份记录均未触发额外复核。"]),
                 "", "## 首 512 张训练图的激活", "",
                 "先沿时间取均值，再按同一位置所有图、编号、节点和通道汇总。静默和满档指该输入的"
                 "输出恰好为 0 和达到上限。普通 ReLU 无上限。有效档数为九档频率的熵取指数，不能直接度量分类信息。",
                 "", "| 模型 | 位置 | 静默 | 满档 | 均方根 | 有效档数 |", "| --- | --- | ---: | ---: | ---: | ---: |"])
    for k, label in ARMS.items():
        for name, site in LOCATIONS.items():
            item = data["activity"][k][name]
            sat = "不适用" if item["saturated"] is None else f"{item['saturated']:.2f}%"
            levels = f"{item['perplexity']:.3f}" if "perplexity" in item else "不适用"
            body.append(f"| {label} | {site} | {item['silent']:.2f}% | {sat} | {item['rms']:.4f} | {levels} |")
    body.extend(["", f"共 {t['new']} 次新增训练、{t['epochs']:,} 轮。训练进程合计 {t['process_hours']:.2f} 小时，"
                 f"单卡分别合并训练时段与首次体检时段后合计 {sum(t['active_hours'].values()):.2f} 卡时。"
                 "后者不含加载、固定复测及封存开销。"
                 "参考[迁移登记](registration.json)、[迁移封存](seal.json)和[原锚点来源](../gin-mechanism/seal.json)。"])
    return "\n".join(body)+"\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=REPORT)
    cli.add_argument("--previous", type=Path, default=PRIOR)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    evidence = combined(args.root, args.previous)
    data = compute(evidence)
    outputs = {"summary.md": markdown(data),
               "summary.json": json.dumps(data, sort_keys=True, indent=2, allow_nan=False)+"\n"}
    if not args.check and any((args.root / name).exists() for name in outputs):
        raise FileExistsError("输出已存在，请使用 --check")
    for name, text in outputs.items():
        path = args.root / name
        if args.check:
            if path.read_text(encoding="utf8") != text:
                raise ValueError(f"{name} 复算不一致")
        else:
            with path.open("x", encoding="utf8", newline="\n") as stream:
                stream.write(text)
    print("checked" if args.check else "generated", len(evidence), data["goal"])


if __name__ == "__main__":
    main()
