"""04k 生成离线报告。正式生成只读两份已经核对封存的 JSON 目录。"""
import argparse
import json
from pathlib import Path

from direct_export import read
from gin_fit import J_REPORT, PRIOR, REPORT
from gin_fit_stats import CANDIDATES, EXTRA, compute
from gin_noise import require
from report_gin_dose import interval, signed, table

LABEL = {"a0": "A0", "a30": "A30", "c0": "C0", "s0": "S0", "s20": "S20", "st0": "Sτ0",
         "at30": "A30τ", "ai30": "A30init", "ct30": "C30τ", "qt20": "gridτ20",
         "st20": "Sτ20", "gt20": "Gτ20"}
ORDER = ("a0", "c0", "a30", *EXTRA, "s0", "s20", *CANDIDATES, "qt20")


def name(row):
    return " − ".join(LABEL[k] for k in row["labels"])


def side(text, pair):
    return {"左侧领先": LABEL[pair[0]]+" 领先", "右侧领先": LABEL[pair[1]]+" 领先"}.get(text, text)


def flag_text(flags):
    return "、".join(f"{LABEL[k]}（{'/'.join(why)}）" for k, why in flags.items()) or "无"


def groups(result):
    rows = []
    for k in ORDER:
        r = result["groups"][k]
        rows.append([LABEL[k], r["source"], f"{r['t_mean']:.3f}", f"{r['v_mean']:.3f}",
                     f"{r['h_mean']:.3f} ± {r['h_sd']:.3f}"])
    return table(["变体", "批次", "T %", "V %", "H 均值 ± 标准差 %"], rows)


def comparisons(result):
    first, more, margins, extra = [], [], [], []
    for r in result["tests"]:
        label = name(r)
        if r["phase"] == "descriptive":
            extra.append([label, signed(r["delta"]), interval(r["welch"]["nominal"]),
                          interval(r["crossed"]["nominal"])])
            continue
        cells = [label, signed(r["delta"]), interval(r["welch"]["adjusted"]),
                 interval(r["crossed"]["adjusted"])]
        if r["phase"] == "first":
            k = result["gates"][r["labels"][0]]
            gate = ("四项全过" if k["all_four"] else "未全过") if k["second_open"] else "未开启"
            first.append(cells+[side(k["first"], r["labels"]), gate])
        else:
            more.append(cells)
        s = r["sensitivity"]
        margins.append([label, interval(r["welch"]["nominal"]), interval(r["crossed"]["nominal"]),
                        interval(s["points"]), interval(s["welch"]), interval(s["crossed"])])
    headings = ["左减右", "差值", "Welch", "编号 × 图"]
    return (table(headings+["与 A30 比较", "第二门"], first), table(headings, more),
            table(["左减右", "Welch 95%", "重抽 95%", "点值范围", "Welch 外界", "重抽外界"], margins),
            table(headings, extra))


def headline(result):
    base = [LABEL[k] for k in CANDIDATES if result["gates"][k]["second_open"]]
    all_four = [LABEL[k] for k in CANDIDATES if result["gates"][k]["all_four"]]
    first = ("达到预设标准、领先普通 A30 的候选为 "+"、".join(base)+"。" if base else
             "三个候选均未达到超过普通 A30 的预设标准。")
    second = ("其中 "+"、".join(all_four)+" 同时通过了四个普通对照。" if all_four else
              "没有一个候选同时通过全部四个普通对照，按方案结束本轮尺度、屏蔽和替代斜率搜索。")
    return first+second


def render(result, folder):
    first, more, margins, extra = comparisons(result)
    interpretation, caution = "", ""
    if "withdrawal" in result:
        by_key = {v["key"]: v for v in result["tests"]}
        main, static = by_key["st20-a30"], by_key["st20-qt20"]
        changed = by_key["gt20-a30"]
        require(result["gates"]["st20"]["all_four"] and
                static["crossed"]["nominal"][0] < 0 < static["crossed"]["nominal"][1] and
                changed["raw"] == "左侧领先" and changed["verdict"] == "未定", "解读与原始结果不符")
        interpretation = (
            f"八步 IF 加 20% 分支 dropout 并把输出除以 100，较普通 A30 高 {main['delta']:.3f} 点，"
            f"较只缩小读出初值的 A30init 高 {by_key['st20-ai30']['delta']:.3f} 点。"
            f"单步静态九档在相同剂量和缩放下达到 {result['groups']['qt20']['h_mean']:.3f}%。"
            f"IF 比它高 {static['delta']:.3f} 点，95% 交叉重抽区间为 {interval(static['crossed']['nominal'])}，"
            f"Welch 区间为 {interval(static['welch']['nominal'])}。两种方法对是否排除零结论不同。"
            "这些结果支持整套训练配方，尚不足以把优势归因于脉冲时序。"
            "相对 A30 还改变了激活、优化设置和 dropout。未覆盖连续有界激活的全部调参机会。\n\n")
        caution = (f"Gτ20 对 A30 的原始差为 {signed(changed['delta'])} 点，"
                   f"每份允许变动一张后点差下界为 {changed['sensitivity']['points'][0]:.3f}，"
                   "低于 1 点门槛，因此首门未定。\n\n")
    b = read(folder/"budget.json")
    return f"""# 八步脉冲 GIN 能否超过调好 dropout 的普通 GIN

[锁定任务](../../tasks/04k-codex-gin-spike-fit.md) · [04j 的剂量与跨架构对照](../gin-dose/summary.md) · [机器结果](summary.json) · [逐份记录](runs.md)

**{headline(result)}**\n\n{interpretation}本页只讨论 CIFAR10-SP 上的标准 GIN。A 表示普通 ReLU，S 表示八步 IF，G 在 S 的基础上调整替代梯度，数字代表分支 dropout 的百分比。所有差值均为左减右，单位为百分点。未定不表示打平。过关也只针对列出的配方和这一份内部留出。

## 对照怎样构造

- 由 04j 两个筛选编号确定普通 30% 和脉冲 20%。A0、S0 是两侧零档，A30、S20 使用入选剂量。C0 是普通版采用脉冲侧学习率和 L2 的零档。换尺度后没有重新搜剂量。
- Sτ0 和 Sτ20 分别在原八步 IF 的零档和 20% 下把输出分数除以 100。Gτ20 相对 Sτ20 仅将所有 IF 的 ATan 斜率参数从 2 改为 0.5。给定相同权重不会改变前向发放，训练会改变学习到的权重。gridτ20 用单步静态九档作描述对照。这里的 τ 表示输出缩放，与膜时间常数无关。
- 普通版 A30τ 将输出及 Adam 耦合 L2 同除 100。A30init 只在初始化时把五个读出头的权重与偏置除以 100。C30τ 用脉冲版的学习率和零 L2，普通 30% dropout，输出除以 100。三者使普通版也有调整尺度的机会。

{groups(result)}

每组均为编号 911 至 918 的八次训练，T 和 V 使用首次最佳验证轮的权重在评估模式下计分，分别为 40,000 张和 5,000 张。H 为按类别分层隔离的 5,000 张图。两批共享这份 H 和同编号的打乱前缀。历史开发训练曾用到这些图，本轮不以 H 调参，也未打开测试集。前批模型直接使用其封存记录。新模型各自在 H 评一次。

## 先比最优筛选剂量，再核对三组调整过的普通版

三条路径先各自比较 A30，首门区间为双侧 Bonferroni 校正后的 98.333% 区间。第二门在首门通过时要求同一路径的其余三个普通对照全部通过。Sτ0 − A30 是 04j 次要项的反向，使用同一组模型、图及重抽随机流，不能当作另一轮独立验证。两任务未合并校正。

{first}

{caution}第二门沿用各自首门的区间水平，仅用于合取判断。以下保留所有数值，包括首门未开启的路径。不根据第二门中的单项做胜负宣称，也不将各区间解释为九项同时覆盖。

{more}

判定一方领先须该方至少高出 1 个百分点，Welch 与同编号同图的交叉重抽校正区间均严格排除零且方向一致，并通过失训与数值保护。首门实用相当须两区间都严格落在 (−1,1) 内并通过保护。交叉重抽每次分别有放回抽 8 个编号与 5,000 张图，共 50,000 次，线性分位数。

## 替代梯度、输出缩放与静态九档

下表为未校正 95% 区间，仅描述效应和不确定性。Gτ20 与 Sτ20 在固定尺度、剂量下只差替代函数，峰值及尾部同时变化。其余对照分开显示缩放输出、叠加 dropout 和替换静态九档的方向。静态九档与 IF 还改变了反传，不能把差值单独归给时序。

{extra}

## 保护与复核

负责人在两批确认成绩公布前暂停 LIF。三方按[撤项条款](../../tasks/04l-withdrawn.md)调整了原定查看条件，仍等 04j、04k 都完成单次留出评估，核对两个 LIF 版本没有启动，确认[首次记录](../../tasks/04l-withdrawn.json)与[封存后记录](../../tasks/04l-withdrawn-final.json)均已推送，才读取两批确认成绩。两次登记提交为 50c02e3、71254a8。其他判断条件不变，本轮没有 LIF 实测结论。

04j 共三份 GCN Sp 在训练中断后从原断点续接或收尾。本批复用的六组都是 GIN，均未中断，旧组没有重训或重新计分。[故障附则](../../tasks/04j-recovery.md)与[实际记录](../gin-dose/records/incident.json)区分了起训版和续接版。后续各批中，同卡的训练进程等全组完成最后一次重载才一起退出，显卡检查和判据不变。

按[任务规定](../../tasks/04k-codex-gin-spike-fit.md)的各自参照，T 均值降低至少 5 点且 V 或 H 降低至少 1 点才标记疑似失训。原标记为{flag_text(result['impaired'])}，保护后为{flag_text(result['impaired_sensitive'])}。涉及任一侧失训的比较保留为未定。每组的每个编号在 H 上各允许改变 1 张，差值范围及交叉重抽端点向两侧各扩 0.04 点，Welch 用标准差与自由度外界。原判断和保护后判断一致才保留。

{margins}

- [实施审批](../../tasks/04k-recovery-reviewed.json)对应提交 `{result['commit']}`。[04j 来源](records/origin.json)、[合成预算](records/budget.json)、[训练登记](records/registration.json)、[训练冻结](records/frozen.json)、[全部封存](records/seal.json)及[回执](receipt.json)可交叉核对。保守训练与评估预算 {b['wall']:.2f} 小时，从本批预检登记至最后一份留出计分用时 {result['elapsed_seconds']/3600:.2f} 小时。
- 根目录下设置 Python 路径含 `src`，用 `python -B scripts/report_gin_fit.py --check` 核对[两批来源](../../scripts/gin_fit_audit.py)、[全部统计](../../scripts/gin_fit_stats.py)和三份报告。输入仅为仓库内的配置和封存记录，不读原始图或已训权重。初值会由脚本重新生成并逐字节核对。Windows 的 PyTorch 2.10.0+cpu 未重建出相同指纹，完整核查请用原 Linux 环境的 PyTorch 2.10.0+cu128。该环境隐藏显卡后仍能重建与登记一致的八组初值。
"""


def manifest(result, records, original):
    rows = []
    for tag in ORDER:
        prior = tag in PRIOR
        src = original if prior else records
        prefix = "../gin-dose/records" if prior else "records"
        for seed, key in zip(result["seeds"], result["groups"][tag]["keys"], strict=True):
            filename = key+".json"
            row = read(src/"training"/filename)
            t = read(src/"reload"/filename)
            h = read(src/"holdout"/filename)
            require(row["job"]["seed"] == seed and row["key"] == key, "逐份编号不一致")
            rows.append([LABEL[tag], seed, row["card"], f"[{key}]({prefix}/training/{filename})",
                         f"{row['selected_epoch']}/{row['epochs']}", f"{row['elapsed_seconds']/60:.2f}",
                         f"[{t['train']/400:.4f}]({prefix}/reload/{filename})", f"{t['val']/50:.2f}",
                         f"[{h['correct']/50:.2f}]({prefix}/holdout/{filename})"])
    return ("# 04k 对照及记录索引\n\n[主报告](summary.md)。共引用 04j 的 48 份，新增 48 份，"
            "每行代表一个训练编号的一种配置。用时为各轮训练及验证的累计分钟数，并发时段重叠。"
            "T 链接到重载报告，H 链接到单次留出计分。\n\n"
            +table(["变体", "编号", "卡", "训练记录", "最佳/总轮", "用时（分）", "T %", "V %", "H %"], rows)+"\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    release = None
    if REPORT.resolve() == Path("results/gin-spike-fit").resolve():
        from gin_withdrawn import check_release
        release = check_release("k", REPORT)
    result = compute()
    if release:
        result["withdrawal"] = release
    reports = {"summary.json": json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2)+"\n",
               "summary.md": render(result, REPORT/"records"),
               "runs.md": manifest(result, REPORT/"records", J_REPORT/"records")}
    for name, text in reports.items():
        path = REPORT/name
        if args.check:
            require(path.read_text(encoding="utf8") == text, "复算不一致 "+name)
        else:
            with path.open("x", encoding="utf8", newline="\n") as output:
                output.write(text)
        print(name, "核对通过" if args.check else "已生成")


if __name__ == "__main__":
    main()
