"""04d / 04e 由封存记录重建主比较、成本和逐项明细，不重评任何网络。"""
import argparse
import json
from collections import defaultdict
from statistics import mean, stdev

import numpy as np

from direct_export import read
from direct_reference import flagged, teacher
from direct_usage import union
from gin_audit import PREVIOUS, audit_tests, check_freeze, inventory
from gin_estimates import common_budget, compare
from gin_extension import plan, validate
from gin_study import ARMS, RESULTS, screening

FAIR = RESULTS / "fair"
EXT = RESULTS / "extension"
LABEL = {"gin": "GIN", "plus": "GIN+"}


def group(numbers):
    if len(numbers) < 2:
        raise ValueError("请保留缺项，不按不完整试验判断")
    return dict(n=len(numbers), scores=numbers, mean=mean(numbers), sd=stdev(numbers))


def extension():
    case = plan()
    baseline = teacher(case)[1]
    new = []
    old = []
    for i in case.seeds:
        path = EXT / f"seed{i}.json"
        row = read(path)
        validate(row, case, i, PREVIOUS)
        new.append(row)
        old.append(read(RESULTS.parent / "direct/trained/cifar10-sp/gin_plus/T4" / path.name))
    if len({r["weights_sha256"] for r in baseline+old+new}) != 8:
        raise ValueError("旧记录与补项不独立")
    ref, t4, t8 = [group([row["test_score"] for row in rows]) for rows in (baseline, old, new)]
    return dict(ann=ref, t4=t4, t8=t8, vs_t4=t8["mean"]-t4["mean"], vs_ann=t8["mean"]-ref["mean"],
                review=flagged(new, baseline),
                detail=[{k:r[k] for k in ("seed", "epochs", "selected_epoch", "val_score",
                                            "test_score", "elapsed_seconds", "peak_allocated_bytes")}
                        for r in new])


def load(root):
    manifest, rows, tests = inventory(root)
    verified = read(root / "verified.json")
    seal = check_freeze(root, manifest, verified["commit"])
    results, hashes = audit_tests(root, tests, rows, seal, verified["commit"])
    if verified != dict(commit=verified["commit"], reports=hashes, seal_sha256=seal):
        raise ValueError("服务器复核摘要不匹配")
    return manifest, rows, results


def occupancy(rows):
    times = defaultdict(list)
    for r in rows:
        for card, start, end in r["windows"]:
            times[card].append((start, end))
    return sum(b-a for values in times.values() for a, b in union(values)) / 3.6e12


def compute(manifest, results, rows, timing):
    by_arm = {}
    for a in ARMS:
        by_arm[a] = {}
        for label, keys in manifest["groups"][a].items():
            scores = group([int(results[k].sum())/100 for k in keys])
            by_arm[a][label] = {
                **scores, "keys": keys, "params": rows[keys[0]]["params"],
                "epochs": [rows[k]["epochs"] for k in keys],
                "seeds": [rows[k]["job"]["seed"] for k in keys],
                "mean_fit_seconds": mean(rows[k]["elapsed_seconds"] for k in keys),
                # 脉冲的独占标定只有 T=8，不能据此推算四步或十六步的训练成本。
                "mean_nominal_train_hours": (None if label in ("T4", "T16") else
                                             mean(rows[k]["epochs"] for k in keys)*timing[a]/3600),
                "max_peak_mib": max(rows[k]["peak_bytes"] for k in keys)/2**20,
            }

    def matrix(arm, label):
        return np.stack([results[k] for k in by_arm[arm][label]["keys"]])

    def budget(arm):
        return [(timing[arm]*rows[j.key]["epochs"], rows[j.key]["val_score"])
                for j in screening(arm)]

    comparisons = {}
    for fam, seed in (("gin", 8101), ("plus", 8102)):
        a, s = fam+"-a", fam+"-s"
        ann = by_arm[a]
        snn = by_arm[s]
        item = compare(matrix(s, "best"), matrix(a, "best"), seed)
        gains = {label: group([round(y-x, 8) for x, y in
                               zip(pair["base"]["scores"], pair["best"]["scores"], strict=True)])
                 for label, pair in (("ann", ann), ("snn", snn))}
        base_gap = snn["base"]["mean"] - ann["base"]["mean"]
        if abs(gains["snn"]["mean"] - gains["ann"]["mean"] - item["delta_pp"] + base_gap) > 1e-8:
            raise ValueError("原配方与调优增量不一致")
        sweep = {name: group(pair["scores"][:2]) for name, pair in (
            ("ann", ann["best"]), ("T4", snn["T4"]), ("T8", snn["best"]), ("T16", snn["T16"]))}
        item.update(base_gap=base_gap, gains=gains, sweep=sweep, budget=common_budget(budget(s), budget(a)))
        if fam == "gin":
            item["expanded"] = compare(matrix(s, "best"), matrix(a, "extra"), seed)
            item["depends_on_search"] = item["verdict"] == "snn" and item["expanded"]["verdict"] != "snn"
        comparisons[fam] = item
    account = {}
    for arm in (*ARMS, "all"):
        subset = [r for r in rows.values() if arm == "all" or r["job"]["arm"] == arm]
        account[arm] = {}
        for phase in ("search", "finalist", "confirm", "all"):
            runs = [r for r in subset if phase == "all" or r["stage"] == phase]
            account[arm][phase] = dict(n=len(runs), epochs=sum(r["epochs"] for r in runs),
                                       process_h=sum(r["elapsed_seconds"] for r in runs)/3600,
                                       union_gpu_h=occupancy(runs),
                                       max_mib=max(r["peak_bytes"] for r in runs)/2**20)
    return dict(arms=by_arm, comparisons=comparisons, costs=account,
                parameters=manifest["parameters"], selection=manifest["selected"], timing=timing)


def build():
    manifest, rows, results = load(FAIR)
    timing = {a: read(FAIR / "timing" / (a+".json"))["nominal_seconds"] for a in ARMS}
    output = compute(manifest, results, rows, timing)
    output["extension"] = extension()
    return output, rows, results


def format_group(g):
    return f"{g['mean']:.3f} ± {g['sd']:.3f}"


def interval(bounds):
    return f"[{bounds[0]:+.3f}, {bounds[1]:+.3f}]"


def numbers(values):
    return "、".join(f"{x:.2f}" for x in values)


def trajectory(rows, keys):
    """记录选定训练的降学习率时点。不用于选参或判定。"""
    items = []
    for key in keys:
        row = rows[key]
        hist = row["history"]
        first = next((h["epoch"] for h in hist if h["lr"] < hist[0]["lr"]), None)
        when = f"第 {first} 轮" if first is not None else "未降低"
        items.append(f"[{row['job']['seed']}](fair/training/{key}.json) 为 {when}、"
                     f"{hist[-1]['train_score']:.2f}%")
    return "，".join(items)


def summary(out, rows=None):
    arms = out["arms"]
    comps = out["comparisons"]
    ex = out["extension"]
    verdict = {"snn": "脉冲版可靠领先", "ann": "普通版可靠领先", "unresolved": "未确认可靠领先"}
    doc = [
        "# CIFAR10-SP 上从头训练的八步脉冲 GIN 能超过普通版吗",
        "",
        "准确率用百分数表示。除明确标注的验证结果外，均来自同一批 10,000 张测试图。"
        "± 为不同训练的样本标准差。"
        "分差为脉冲减普通，单位为百分点。正值有利于脉冲。"
        "本页由[复算脚本](../../scripts/report_gin_verify.py)生成。"
        "可查[如何解读和复核](../../docs/GIN-VERIFY.md)、[锁定方案](../../tasks/04e-codex-gin-fair.md)、[全部训练明细](runs.md)、[统计原值](summary.json)及[评测凭据](fair/verified.json)。",
        "",
        "## 主比较",
        "",
        "| 骨架 | 每侧训练数 | 普通版 | 脉冲版 | 分差 | Welch 区间 | 交叉重采样区间 | 判定 |",
        "| --- | ---: | ---: | ---: | ---: | --- | --- | --- |",
    ]
    for f, name in LABEL.items():
        q, a, s = comps[f], arms[f+"-a"]["best"], arms[f+"-s"]["best"]
        doc.append(f"| {name} | {a['n']} | {format_group(a)} | {format_group(s)} | {q['delta_pp']:+.3f} "
                   f"| {interval(q['welch']['0.975'])} | {interval(q['crossed']['0.975'])} | {verdict[q['verdict']]} |")
    doc += [
        "",
        "两个主问题均看优化后的八步。两种双侧 97.5% 区间都排除零，且均值相差至少 1 个百分点，才确认对应一方可靠领先。"
        "交叉重采样对训练编号独立抽样，对相同测试图片同步抽样。未满足条件不能解释成两方等效。"
        "主比较控制新增的候选数、骨架和选轮标准，计算时间另计。"
        "该测试划分以前用过，不能解释为在另一个新数据集上已复现。",
        "",
        f"每个标准 GIN 有 {out['parameters']['gin']:,} 个可训练参数，每个 GIN+ 有 {out['parameters']['plus']:,} 个。"
        "同一骨架内双方参数量、初始参数和采样顺序相同。普通版用 ReLU，脉冲版用 IF、多步联合归一化和时间平均。"
        "比较的是两套完整训练方法，不能据此把分差归因于某一个机制。",
        "",
        "## 优化带来多少提升",
        "",
        "原配方包括过去四步选出的脉冲参数。这里统一用新的训练编号和验证首次最高轮，"
        "固定八步，配置若相同就共用一次训练。每一行的增量均为该模型优化后减优化前。",
        "",
        "| 模型 | 原配方 | 调优后 | 增量 | 选中候选编号 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for f, name in LABEL.items():
        for suffix, label, who in (("a", "普通", "ann"), ("s", "脉冲", "snn")):
            g = arms[f+"-"+suffix]
            gain = comps[f]["gains"][who]["mean"]
            doc.append(f"| {label} {name} | {format_group(g['base'])} | {format_group(g['best'])} "
                       f"| {gain:+.3f} | {out['selection'][f+'-'+suffix]} |")
    doc += ["", "逐次分数按训练编号从小到大列出。标准档 801–806，强档 801–805。", "",
            "| 模型 | 原配方逐次分数 | 调优后逐次分数 |", "| --- | --- | --- |"]
    for f, name in LABEL.items():
        for suffix, label in (("a", "普通"), ("s", "脉冲")):
            g = arms[f+"-"+suffix]
            doc.append(f"| {label} {name} | {numbers(g['base']['scores'])} | {numbers(g['best']['scores'])} |")
    if rows is not None:
        doc += ["", "事后核查普通 GIN 原配方中两个较低分数对应的训练，首次使用较低学习率的轮次和末轮训练准确率分别为下列数值。"
                + trajectory(rows, arms["gin-a"]["base"]["keys"][3:5])
                + "。两次均保留。两个标准版都固定 dropout 为 0。各阈值的初筛验证分见[训练记录解读](../../docs/GIN-VERIFY.md)。"]
    doc += ["", "标准档双方各选 12 组，强档各选 8 组。编号从 0 开始，参数见[候选表](../../tasks/04e-codex-gin-fair.md)。"
            "下表比较同档的两方，分差变化等于脉冲版的优化增量减去普通版的优化增量。", "",
            "| 骨架 | 原配方分差 | 调优后分差 | 分差变化 |",
            "| --- | ---: | ---: | ---: |"]
    for f, name in LABEL.items():
        q = comps[f]
        doc.append(f"| {name} | {q['base_gap']:+.3f} | {q['delta_pp']:+.3f} "
                   f"| {q['delta_pp']-q['base_gap']:+.3f} |")
    expanded = comps["gin"]["expanded"]
    doc += [
        "",
        "## 补充区间和稳健性",
        "",
        "以下为同一对比的普通双侧 95% 区间。主判定仍按 97.5% 区间执行。",
        "",
        "| 对比 | Welch 区间 | 交叉重采样区间 |",
        "| --- | --- | --- |",
    ]
    for name, item in (("GIN", comps["gin"]), ("GIN+", comps["plus"]), ("GIN 扩大搜索", expanded)):
        doc.append(f"| {name} | {interval(item['welch']['0.95'])} | {interval(item['crossed']['0.95'])} |")
    doc += [
        "",
        "## 扩大普通版搜索和变更步数",
        "",
        f"普通标准 GIN 把搜索从 12 组扩至 24 组后，准确率为 {format_group(arms['gin-a']['extra'])}%。"
        f"主脉冲模型相对它的差值为 {expanded['delta_pp']:+.3f} 点，"
        f"两个 97.5% 区间为 {interval(expanded['welch']['0.975'])}、"
        f"{interval(expanded['crossed']['0.975'])}，判定为{verdict[expanded['verdict']]}。"
        + ("**原优势依赖搜索范围。**" if comps["gin"]["depends_on_search"] else ""),
        "",
        "以下仅取 801、802 两个训练编号。脉冲配置统一由八步选出，四步与十六步均未另行调参。这是探索，不能用最高的一列替换主比较。",
        "",
        "| 骨架 | 普通版 | 四步 | 八步 | 十六步 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for f, name in LABEL.items():
        doc.append("| " + name + " | " + " | ".join(format_group(g) for g in comps[f]["sweep"].values()) + " |")
    pair = comps["gin"]["sweep"]
    doc += [
        "",
        f"标准档四步相对相同编号的普通版为 {pair['T4']['mean']-pair['ann']['mean']:+.3f} 点。"
        "本次只对八步作主判定。",
    ]
    if rows is not None:
        doc += ["", "事后比较标准脉冲 GIN 的首次降学习率轮次和末轮训练准确率。八步时，"
                + trajectory(rows, arms["gin-s"]["best"]["keys"][:2])
                + "。十六步时，" + trajectory(rows, arms["gin-s"]["T16"]["keys"])
                + "。原配方可能不适合十六步训练，不能据此认定步数更多本身有害。"]
    doc += [
        "",
        "## 04d 历史配方补项",
        "",
        f"沿用[任务 04](../direct/summary.md)已选设置，仅把 GIN+ 改为八步。"
        f"两次分别为 {numbers(ex['t8']['scores'])}%，均值 {format_group(ex['t8'])}%。"
        f"相对四步的 {ex['t4']['mean']:.3f}% 为 {ex['vs_t4']:+.3f} 点，"
        f"相对 D15 四份普通版的 {ex['ann']['mean']:.4f}% 为 {ex['vs_ann']:+.4f} 点。"
        "这组只描述已有配方，不参与上面的检验。"
        + ("已触发五点差距复核提示。" if ex["review"] else "未触发五点差距复核提示。"),
        "",
        "| 种子 | 轮数 | 选中轮 | 验证 | 测试 | 训练含验证耗时 h | 显存峰值 MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in ex["detail"]:
        doc.append(f"| [{r['seed']}](extension/seed{r['seed']}.json) | {r['epochs']} | {r['selected_epoch']} "
                   f"| {r['val_score']:.2f} | {r['test_score']:.2f} | {r['elapsed_seconds']/3600:.3f} "
                   f"| {r['peak_allocated_bytes']/2**20:.1f} |")
    doc += [
        "",
        "## 成本和预算",
        "",
        "下列统计限 04e。标定每次独占一张卡，另一张卡上有 04d 作业，CPU 等资源共享。"
        "取 4 个完整训练轮次中后 3 轮均值，不含验证、启动、评测、写盘。"
        "脉冲标定仅针对八步。四步和十六步只列实测进程耗时，未估算其独占成本。"
        "实际时段按每张卡上的训练与验证窗口取并集，计入窗口内等待时间，"
        "并发进程的耗时不可相加当作总卡时。汇总行去除跨组的重叠。",
        "",
        "显存按单个进程的已分配峰值统计。主比较列只取调优后的普通版和八步版，全部列包括十六步训练。",
        "",
        "| 模型 | 标定秒/轮 | 优化版每次估计训练卡时 | 全部训练数 | 总轮数 | 进程小时 | 时段并集卡时 | 主比较峰值 MiB | 全部峰值 MiB |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in (*ARMS, "all"):
        c = out["costs"][key]["all"]
        label = "全部" if key == "all" else ("普通 " if key.endswith("-a") else "脉冲 ") + LABEL[key.split("-")[0]]
        timing = ("— | —" if key == "all" else
                  f"[{out['timing'][key]:.3f}](fair/timing/{key}.json) | {arms[key]['best']['mean_nominal_train_hours']:.3f}")
        peak = "—" if key == "all" else f"{arms[key]['best']['max_peak_mib']:.1f}"
        doc.append(f"| {label} | {timing} | {c['n']} | {c['epochs']} | {c['process_h']:.3f} "
                   f"| {c['union_gpu_h']:.3f} | {peak} | {c['max_mib']:.1f} |")
    doc += ["", "下列结果在相同估计训练卡时内随机重排首轮候选 10,000 次，比较能完成的候选中的最佳验证准确率。"
            "给出均值和第 2.5、50、97.5 百分位。空前缀不计分，单独计数。该比较不使用测试集，不能当成相同实测卡时下的测试胜负。", ""]
    for f, name in LABEL.items():
        budget = comps[f]["budget"]
        for k, label in (("ann", "普通"), ("snn", "脉冲")):
            b = budget[k]
            estimate = (f"{b['mean']:.3f}%（{numbers(b['quantiles'])}）"
                        if b["mean"] is not None else "预算不足以运行任何配置")
            doc.append(f"- {label} {name} 在 {budget['seconds']/3600:.3f} 卡时内平均完成 {b['mean_trials']:.2f} 组，"
                       f"最佳验证精度为 {estimate}，空前缀 {b['empty']} 次。")
    return "\n".join(doc) + "\n"


def detail(out, rows, results):
    doc = [
        "# 04e 训练与测试明细",
        "",
        "主选择、原配方和探索共用相同权重时只计一次。a 为普通版，s 为脉冲版，plus 为 D15 强档。"
        "开发种子 701、702 不做测试。参数依次为学习率倍数、权重衰减、dropout、IF 阈值。"
        "训练链接中有全部逐轮记录，测试链接含逐图对错和封存摘要。",
        "",
        "| 分组 | 用途 | 训练记录 |",
        "| --- | --- | --- |",
    ]
    role = {"base":"原配方", "best":"选中配方", "extra":"扩大搜索", "T4":"四步迁移", "T16":"十六步迁移"}
    for name, arms in out["arms"].items():
        for label, stats in arms.items():
            doc.append(f"| {name} | {role[label]} | " + "、".join(
                f"[{key}](fair/training/{key}.json)" for key in stats["keys"]) + " |")
    doc += ["", "| 记录 | 参数 | 轮数 | 选中轮 | 验证 | 测试 | 进程小时 | 峰值 MiB |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for key, row in sorted(rows.items()):
        p = row["params"]
        params = " / ".join("—" if p[k] is None else f"{p[k]:g}"
                            for k in ("factor", "decay", "dropout", "threshold"))
        score = (f"[{results[key].sum()/100:.2f}](fair/evaluation/{key}/report.json)"
                 if key in results else "未测试")
        doc.append(f"| [{key}](fair/training/{key}.json) | {params} | {row['epochs']} | "
                   f"{row['selected_epoch']} | {row['val_score']:.2f} | {score} | "
                   f"{row['elapsed_seconds']/3600:.4f} | {row['peak_bytes']/2**20:.1f} |")
    return "\n".join(doc) + "\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    out, rows, results = build()
    texts = {"summary.md": summary(out, rows), "runs.md": detail(out, rows, results),
             "summary.json": json.dumps(out, indent=2, ensure_ascii=False, allow_nan=False)+"\n"}
    for name, content in texts.items():
        path = RESULTS / name
        if args.check:
            if path.read_text(encoding="utf8") != content:
                raise ValueError(f"{name} 复算不一致")
        else:
            with path.open("x", encoding="utf8", newline="\n") as target:
                target.write(content)
    print("verified", len(rows), "training records", len(results), "assessments")


if __name__ == "__main__":
    main()
