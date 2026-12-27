"""04j · 本地复核封存材料并生成中文报告，不加载图或模型。"""
import argparse
import json
from pathlib import Path

from direct_export import read
from gin_dose import BASES, PCTS, REPORT, SEARCH, Dose
from gin_dose_stats import compute
from gin_noise import require

NAMES = {
    "fixed": "GIN，Ap − S0", "tuned": "GIN，Sp − Ap", "grid": "GIN，Sp − grid",
    "temp": "GIN，Ap − Sτ0", "gin-base": "GIN，S0 − A0", "gin-common": "GIN，S0 − C0",
    "gcn-base": "GCN，S0 − A0", "gcn-common": "GCN，S0 − C0",
    "gcn-tuned": "GCN，Sp − Ap",
    "interaction-common": "两架构增量差，S0 − C0", "interaction-tuned": "两架构增量差，Sp − Ap",
    "gin-a-gain": "GIN，Ap − A0", "gin-s-gain": "GIN，Sp − S0",
    "gcn-a-gain": "GCN，Ap − A0", "gcn-s-gain": "GCN，Sp − S0",
}
EDIT = {"gin": "GIN", "gcn": "GCN", "temp": "Sτ0"}


def table(titles, rows):
    def line(values):
        require(len(values) == len(titles) and all(str(v) for v in values), "表格含空列")
        return "| " + " | ".join(map(str, values)) + " |"
    return "\n".join([line(titles), line(["---"]+["---:"]*(len(titles)-1)), *map(line, rows)])


def signed(x):
    return f"{x:+.3f}".replace("-", "−")


def interval(pair):
    return "[" + ", ".join(map(signed, pair)) + "]"


def outcomes(result):
    rows, nominal, detail, secondary = [], [], [], []
    for t in result["tests"]:
        name = NAMES[t["key"]]
        if "missing" in t:
            secondary.append([name, "预检未纳入", "未评", "未评"])
            continue
        if t["primary"]:
            protect = t["sensitivity"]
            rows.append([name, signed(t["delta"]), interval(t["welch"]["adjusted"]),
                         interval(t["crossed"]["adjusted"]), t["verdict"]])
            nominal.append([name, interval(t["welch"]["nominal"]), interval(t["crossed"]["nominal"])])
            detail.append([name, interval(protect["points"]), interval(protect["welch"]),
                           interval(protect["crossed"]), t["raw"], protect["verdict"]])
        else:
            secondary.append([name, signed(t["delta"])+("（同一组）" if t["shared"] else ""),
                              interval(t["welch"]["nominal"]), interval(t["crossed"]["nominal"])])
    return (table(["主项", "差值", "Welch", "编号 × 图", "结论"], rows),
            table(["主项", "Welch 95%", "编号 × 图 95%"], nominal),
            table(["主项", "点值范围", "Welch 外界", "重抽外界", "原判断", "保护后"], detail),
            table(["次要项", "差值", "Welch", "编号 × 图"], secondary))


def group_table(result):
    rows, aliases, unique = [], [], {}
    for slug, row in result["groups"].items():
        model, label = slug.split("-")
        keys = tuple(row["keys"])
        if keys in unique:
            aliases.append(f"{slug} 与 {unique[keys]}")
        else:
            unique[keys] = slug
        rows.append([EDIT[model]+" "+EDIT.get(label, label), str(row["p"])+"%",
                     f"{row['t_mean']:.3f}", f"{row['v_mean']:.3f}",
                     f"{row['h_mean']:.3f} ± {row['h_sd']:.3f}"])
    names = "、".join(aliases)+" 共用同一组权重，不算独立重复。" if aliases else "各逻辑组没有重复配置。"
    return table(["架构与组别", "入选或固定 p", "T %", "V %", "H 均值 ± 标准差 %"], rows)+"\n\n"+names


def screen_table(result):
    rows = []
    curves = result["screen"]
    for i, p in enumerate(PCTS):
        cells = [f"{p}%"]
        for key in ("gin-a", "gin-s", "gcn-a", "gcn-s"):
            row = curves[key][i]
            require(row["p"] == p and len(row["counts"]) == 2, "剂量或编号数不符")
            score = f"{sum(row['counts'])/100:.3f}"
            cells.append("**"+score+"**" if result["chosen"]["doses"][key] == p else score)
        rows.append(cells)
    return table(["分支 dropout", "GIN 普通", "GIN 八步", "GCN 普通", "GCN 八步"], rows)


def baselines(result):
    scores = result["gcn_base"]
    table_rows = []
    for lr, wd in BASES:
        counts = [scores[Dose("gcn", "a", lr, wd, 0, s).key] for s in SEARCH]
        table_rows.append([f"{lr*.001:.3f}", f"{wd*.0001:.4f}", *counts, f"{sum(counts)/100:.3f}",
                           "入选" if result["chosen"]["gcn"] == [lr, wd] else "未选"])
    return table(["学习率", "L2", "901 正确数", "902 正确数", "V 均值 %", "基筛"], table_rows)


def flags(items):
    return "、".join(k+"（"+"/".join(v)+"）" for k, v in items.items()) or "无"


def render(result, folder):
    primary, nominal, protection, secondary = outcomes(result)
    tests = {r["key"]: r for r in result["tests"]}
    doses, recipe = result["chosen"]["doses"], result["chosen"]["gcn"]
    temp = tests["temp"]
    if "missing" in temp:
        stress = "合成预算未纳入 Sτ0。没有复核旧验证 65.843% 的高分配方。"
    else:
        stress = f"对历史高分配方 Sτ0，Ap − Sτ0 为 {signed(temp['delta'])} 点，仅作描述。"
    budget = read(folder/"budget.json")
    elapsed = budget["full_wall" if result["chosen"]["include_temp"] else "reduced_wall"]
    edge = [name for name, p in doses.items() if p in (0, 50)]
    if recipe[0] in (1, 4):
        edge.append("普通 GCN 学习率")
    if recipe[1] in (0, 1):
        edge.append("普通 GCN 的 L2")
    choice = ("本轮"+"、".join(edge)+"触及搜索边界，未扩档。" if edge
              else "入选概率、GCN 学习率均在搜索范围内部。")
    if list(recipe) == [4, 1]:
        choice += "入选学习率 0.004 和 L2 0.0001 都处在各自网格的上限。"
    comparison = (f"普通 GIN 选中 {doses['gin-a']}% dropout" if doses["gin-a"] else
                  "普通 GIN 选中 0%，没有加入 dropout")
    zero = [k for k, p in doses.items() if p == 0]
    baseline = ("\n\n"+"、".join(zero)+" 选中零档，没有加入 dropout。" if zero else "")
    repeated = ("\n\n脉冲 GIN 选中零档，前两项使用相同的两组模型，方向相反。"
                "这是同一个对照，校正数仍为三项。" if not doses["gin-s"] else "")
    return f"""# 标准 GIN 的 dropout 能否追上八步脉冲

[冻结方案](../../tasks/04j-codex-gin-dose.md) · [完整结果](summary.json) · [逐份训练与复核](runs.md) · [跨架构文献](../../docs/research/gin-architecture-contrasts.md)

{comparison}，脉冲 GIN 选中 {doses['gin-s']}%。**普通入选配方对未加屏蔽、未改输出尺度的脉冲 GIN 差 {signed(tests['fixed']['delta'])} 点，双方都选剂量后脉冲减普通为 {signed(tests['tuned']['delta'])} 点。** {stress} 普通版的读出初值调整在配套的 04k 中另作对照。此处 Sp 未调整输出尺度。

## 留出确认

每组为 911 到 918 的 8 个新训练编号。T 为这轮实际训练的 40,000 张图，V 为选轮和选剂量所用的原 5,000 张验证图。H 为从原训练文件分层隔离的 5,000 张图，每类 500 张。只在本轮配置、权重、选轮和重载全部冻结后，对每份唯一确认模型在 H 做一次评估。H 是内部开发留出，旧实验训练过其中的图。原测试集未打开。

A0、S0 为两侧原配方零档，Ap、Sp 为各自入选剂量。C0 为普通版照用脉冲优化配方且 p=0。grid 是用 Sp 的优化配方和剂量训练的单步静态九档。Sτ0 只将 S0 的输出除以 100。T、V、H 均按最佳权重的评估模式计分。标准差按编号间样本标准差计算。

{group_table(result)}{baseline}

## 主检验

差值按左减右，单位为百分点。两列区间均为三项双侧 Bonferroni 校正后的单项 98.333% 区间。Welch 反映编号间波动，交叉重抽先在同编号同图上作差，再将编号和图分开有放回抽取，共 50,000 次。三项共享模型和图，彼此相关。

{primary}{repeated}

下表另列名义 95% 区间，只作描述。判定始终用上表的校正区间和保护结果。

{nominal}

点值至少领先 1 点且两种校正区间均严格排除零、通过下列保护并无失训，才判该侧领先。只有两种区间都严格位于 ±1 点内并通过保护，才称实用相当。“未定”不能读成打平。即使 Sp 在同一任务上同时高于 Ap 和 grid，也只限于本轮分支位置、剂量网格和训练配方。grid 未单独调参，反向传播也不同，不能把剩余分差全部归因于时序。

### 数值敏感性

每份 H 正确数允许改变 1 张，两组差移动最多 0.04 点，保守外移重抽端点并重新约束 Welch 半宽。仅有首测位图，不能排除多张图正负相抵的变化。若干预相对同侧零档的 T 均值下降至少 5 点，且 V 或 H 下降至少 1 点，标记疑似失训。该检查固定 T 和 V，H 的边界从严。原标记为{flags(result['impaired'])}，保护后为{flags(result['impaired_sensitive'])}。

{protection}

## 跨架构和次要对照

同一批 H 上，分别算脉冲相对普通的变化，再用 GIN 的变化减 GCN 的变化。正值指 GIN 获益更多，负值指 GCN 获益更多。表中区间为未校正 95%，只报告方向与不确定性。宽度、读出、激活数、训练轨迹和历史调参预算仍有差别，不能把交互解释成求和聚合的因果效应。

{secondary}

## 筛选过程

每格给出 901、902 两份在 V 的首次最佳准确率的均值，单位为百分数。加粗表示同列两份正确数之和最高，持平取较小的 p。这里没有用 H 选剂量，不能把筛选峰值当作新编号的表现。{choice}

{screen_table(result)}

普通 GCN 先做下表六组基础配方，复用获选的 p=0 作剂量起点，因此零档会略占选择便宜。普通 GIN 沿用学习率 0.002、L2 为 0.0001。两种八步 IF 和 C0 使用学习率 0.004、L2 为 0，IF 阈值为 4。

{baselines(result)}

{recovery_note(result)}## 可复现性

负责人在两批确认成绩公布前暂停 LIF。三方按[撤项条款](../../tasks/04l-withdrawn.md)调整了原定查看条件，仍等 04j、04k 都完成单次留出评估，核对两个 LIF 版本没有启动，确认[首次记录](../../tasks/04l-withdrawn.json)与[封存后记录](../../tasks/04l-withdrawn-final.json)均已推送，才读取两批确认成绩。两次登记提交为 50c02e3、71254a8。其他判断条件不变，本轮没有 LIF 实测结论。

- [审批](../../tasks/04j-reviewed.json)对应实施提交 `{result['commit']}`，服务器双卡，每份训练单卡。[预算预检](records/budget.json)估计 {elapsed:.2f} 小时，从分离数据至最后一次 H 评估共 {result['elapsed_seconds']/3600:.2f} 小时，包含阶段切换及复核。共训练 {result['count']} 份，H 评估 {result['unique_confirm']} 份。
- [登记](records/registration.json) · [基础配方](records/base.json) · [选参及去重](records/panel.json) · [开 H 前冻结](records/frozen.json) · [全体封存](records/seal.json) · [回执](receipt.json)。原始图、权重和断点始终留在服务器。
- 以原服务器 Linux 环境的结果为准。跨平台浮点尾数可见差异，Windows 上四个次要区间端点相差不超过 4.5 × 10⁻¹⁶ 点。\n- 仓库根目录设置 Python 路径含 `src`，运行 `python -B scripts/report_gin_dose.py --check` 重算所有区间并核对报告。来源核验、调度重放和统计分别见[证据检查](../../scripts/gin_dose_audit.py)与[检验实现](../../scripts/gin_dose_stats.py)。
"""


def recovery_info(report):
    """只就独立留档核对恢复实施及时间。统计判据、估计和主次顺序不变。"""
    import gin_recovery as r
    folder = report/"records"
    approval = read(r.PLAN.parent/"04j-recovery-reviewed.json")
    receipt = read(report/"receipt.json")
    binding = r.binding(folder, approval["commit"])
    require(approval["original_commit"] == receipt["commit"] == r.ORIGINAL
            and approval["plan_commit"] == r.LOCK and approval["recovery_plan_sha256"] == r.PLAN_SHA
            and approval["evidence_sha256"] == r.WITNESS_SHA and receipt["first_exit"] == 1
            and receipt["resume_exit"] == receipt["exit"] == 0
            and all(receipt[k] == v for k, v in binding.items()), "续接实施审批或回执不符")
    for part in ("frozen", "seal"):
        saved = read(folder/(part+".json"))
        require(all(saved[k] == v for k, v in binding.items()), "封存未绑定续接")
    stamp = read(folder/"incident.json")
    items = []
    for job in r.JOBS:
        row = read(folder/"training"/(job.key+".json"))
        r.check_row(row, stamp)
        before = row["recovery"]["epochs"]
        items.append(dict(key=job.key, original_epochs=before, added_epochs=row["epochs"]-before,
                          windows=row["windows"], finished_before=row["recovery"]["done"]))
    affected = ["gcn-tuned", "interaction-tuned", "gcn-s-gain"]
    return dict(**binding, jobs=items, affected=affected)


def recovery_note(result):
    info = result.get("recovery")
    if not info:
        return ""
    rows = []
    for item in info["jobs"]:
        key, windows = item["key"], item["windows"]
        gap = "仅收尾" if item["finished_before"] else f"{(windows[1][1]-windows[0][2])/6e10:.2f}"
        rows.append([f"[{key}](records/training/{key}.json)", item["original_epochs"],
                     item["added_epochs"], len(windows), gap])
    detail = ("编号 911、915、917 分别选中第 200、159、184 轮，都不晚于中断前最后一个完整轮次。"
              if "withdrawal" in result else "")
    return ("## 训练中断与续接\n\n"
            "在尚未查看确认成绩时，卡 0 检查某个进程的工作目录失败，原训练协调器退出。"
            "故障与同卡进程退场时间相邻，具体进程无法追认。"
            "按三方事后锁定的[故障附则](../../tasks/04j-recovery.md)及"
            "[单独审批](../../tasks/04j-recovery-reviewed.json)，仅三份 GCN Sp 使用原始轮末状态续接或收尾。"
            "原先完成的 151 份训练、93 份重载及原失败记录保留。"
            "没有重复已落盘的轮次，打断的未落盘片段可能重做。不能保证 GPU 轨迹与不中断时逐位相同。\n\n"
            + table(["原训练键", "原完整轮", "追加轮", "训练时段数", "时段间隔（分）"], rows)
            + "\n\n涉及的次要项为 GCN Sp − Ap、两架构的 Sp − Ap 增量差和 GCN Sp − S0。"
            f"三个 GIN 主检验都不使用这三份。{detail}"
            f"恢复实施为 `{info['recovery_commit']}`。"
            "[原始摘要](../../tasks/04j-interruption.json) · [续接凭据](records/incident.json)。"
            "总墙钟包含停机与审查，逐份用时只累计实际训练和验证。\n\n")


def runs(result, folder):
    groups = {}
    for name, group in result["groups"].items():
        for key in group["keys"]:
            groups.setdefault(key, []).append(name)
    sections = []
    for stage, title in (("base", "普通 GCN 基筛"), ("screen", "剂量新增项"), ("confirm", "确认")):
        records = []
        for path in sorted((folder/"training").glob("*.json")):
            row = read(path)
            if row["stage"] != stage:
                continue
            key = row["key"]
            cfg = row["job"]
            if stage == "confirm":
                tv = read(folder/"reload"/path.name)
                h = read(folder/"holdout"/path.name)
                t_score = f"[{tv['train']/400:.4f}](records/reload/{path.name})"
                h_score = f"[{h['correct']/50:.2f}](records/holdout/{path.name})"
            else:
                t_score, h_score = "未复测", "未评"
            note = "（中断后收尾）" if row.get("recovery", {}).get("done") else "（续接）" if "recovery" in row else ""
            records.append([f"[{key}](records/training/{path.name}){note}",
                            "、".join(groups.get(key, [cfg["family"]+"-"+cfg["kind"]])),
                            cfg["seed"], f"{cfg['lr_milli']*.001:.3f}", f"{cfg['l2_1e4']*.0001:.4f}",
                            f"{cfg['percent']}%", f"{row['selected_epoch']}/{row['epochs']}",
                            f"{row['elapsed_seconds']/60:.2f}", t_score, f"{row['val_score']:.2f}", h_score])
        sections.append("## "+title+"\n\n"+table(
            ["唯一训练键", "逻辑组", "编号", "lr", "L2", "p", "最佳轮/总轮", "用时（分）", "T %", "V %", "H %"],
            records))
    intro = ("# 04j · 每次训练与评估\n\n[结论、符号与计算方式](summary.md)。每行对应一份独立训练。"
             "用时指各轮训练与验证的累计分钟数，同卡并发时不同训练的时间会重叠。"
             "前两阶段仅使用 T 和 V。确认阶段的 T 是最佳轮权重在评估模式下的复测。"
             "V 为首次最高正确率，每份确认权重重新加载后正确数必须吻合。H 仅评一次。"
             "逻辑组重合时，同一行列出全部名称。普通 GCN 获选的零档分数直接从基筛复用。")
    return "\n\n".join([intro, *sections])+"\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true", help="只核对归档，禁止覆盖")
    args = parser.parse_args()
    release = None
    if REPORT.resolve() == Path("results/gin-dose").resolve():
        from gin_withdrawn import check_release
        release = check_release("j", REPORT)
    result = compute()
    if release:
        result["withdrawal"] = release
    if (REPORT/"records/incident.json").exists():
        result["recovery"] = recovery_info(REPORT)
    reports = {"summary.json": json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+"\n",
               "summary.md": render(result, REPORT/"records"),
               "runs.md": runs(result, REPORT/"records")}
    for name, value in reports.items():
        path = REPORT/name
        if args.check:
            require(path.read_text(encoding="utf8") == value, name+" 复算不一致")
        else:
            with path.open("x", encoding="utf8", newline="\n") as stream:
                stream.write(value)
        print(name, "核对通过" if args.check else "已生成")


if __name__ == "__main__":
    main()
