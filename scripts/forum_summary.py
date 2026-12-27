"""05a 只从已经封存的匿名汇总生成表和图上显示的数值，不读取逐例文件，不重新抽样。"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

LABELS = dict(gin="GIN", gcn="GCN", sage="GraphSAGE-mean", gatv2="GATv2", pna="PNA",
              ginmean="GIN-mean", sets="DeepSets", gru="GRU", transformer="Transformer",
              full="LightGBM（完整）", time="LightGBM（仅时间）", logit="逻辑回归", constant="常数")
GRAPH = ("gcn", "sage", "gatv2", "pna")
FIXED = ("logit", "constant")
RIVALS = tuple(k for k in LABELS if k not in ("gin", "ginmean"))


def need(test):
    if not test:
        raise ValueError("匿名汇总与预设或凭据不符")


def timing(records, start, stop):
    return (records[stop]["ns"]-records[start]["ns"])/1e9


def utc(ns):
    return datetime.fromtimestamp(ns//10**9, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S")


def group(metric, model):
    """确定性方法只列一份。展示为百分数，Brier 保留原单位。"""
    study = model[metric]
    scale = 1 if metric == "brier" else 100
    nd = 5 if metric == "brier" else 3
    val = f"{scale*study['mean']:.{nd}f}"
    if len(study["individual"]) > 1:
        val += f" ± {scale*study['sd']:.{nd}f}"
    return val


def intervals(item):
    lo, hi = item["envelope"]
    return f"{item['delta']:+.3f} ［{lo:+.3f}, {hi:+.3f}］"


def settings(model, cfg):
    if model == "constant":
        return "训练正例率，验证多数类"
    if model == "logit":
        return f"C={cfg['C']:g}"
    if model in ("full", "time"):
        return (f"{cfg['num_leaves']} 叶，叶下限 {cfg['min_data_in_leaf']}，"
                f"步长 {cfg['learning_rate']}，L2={cfg['lambda_l2']:g}")
    return f"学习率 {cfg['lr']}，dropout {cfg['dropout']:.0%}"


def print_table(lines, headers, rows):
    lines.extend(["| "+" | ".join(headers)+" |", "|"+"|".join(["---"]*len(headers))+"|"])
    for row in rows:
        need(len(row) == len(headers))
        lines.append("| "+" | ".join(row)+" |")
    lines.append("")


def make(folder):
    files = ("results.json", "weekly.json", "training.json", "receipts.json", "trials.jsonl")
    for name in files:
        need(not (folder/name).is_symlink() and (folder/name).is_file())
    hashes = {k: sha256((folder/k).read_bytes()).hexdigest() for k in files}
    result, train, receipts = [json.loads((folder/name).read_bytes())
                               for name in ("results.json", "training.json", "receipts.json")]
    trials = [json.loads(line) for line in (folder/"trials.jsonl").read_bytes().splitlines()]
    events = {q["step"]: q for q in receipts["timeline"]}
    need(len(events) == len(receipts["timeline"]) == 14 and
         hashes["results.json"] == events["results"]["sha256"] and
         hashes["weekly.json"] == result["weekly"] and result["seal"] == events["sealed"]["sha256"])
    need(result["commit"] == train["commit"] == receipts["commit"] and
         train["primary"] == result["primary"] in ("balanced", "accuracy") and len(trials) == train["fits"] == 401)
    need(len(receipts["predictions"]) == train["predicted_models"] == 90 and
         set(train["panel"]) == set(result["metrics"]) == set(LABELS))
    need(all(s["seed"] == 51917 and s["draws"] == 50_000 and set(s["contrasts"]) == set(LABELS)-{"gin"}
             for s in (result["main"], result["sensitivity"])))
    need(result["sensitivity"]["descriptive_only"])
    n, pos = result["n"], result["positive"]
    need(0 < pos < n and all(p["n"] == n for p in receipts["predictions"]))
    need({p["key"] for p in receipts["predictions"]} == {q["key"] for q in trials if q["selected"]})
    main = result["main"]
    perf = result["metrics"]
    keys = (result["primary"], "auc")
    cls = "平衡准确率" if keys[0] == "balanced" else "准确率"
    vals = {k: {m: perf[k][m]["mean"]*100 for m in ("balanced", "auc", "accuracy", "ap")} for k in LABELS}
    pair = {m: vals["full"][m]-vals["time"][m] for m in keys}
    majority = max(pos, n-pos)/n*100
    passed = {k: all(main["contrasts"][k][q]["passed"] for q in keys)
              for k in main["contrasts"]}
    need(main["graph"] == all(passed[k] for k in GRAPH) and
         main["all_rivals"] == all(passed[k] for k in RIVALS))
    counts = {"all_rivals": sum(passed[k] for k in RIVALS), "graph": sum(passed[k] for k in GRAPH)}
    elapsed = {p: timing(events, p+"-start", p+"-done") for p in ("screen", "confirm", "infer")}
    elapsed["to_freeze"] = timing(events, "registered", "frozen")
    elapsed["to_score"] = timing(events, "registered", "results")
    metrics = ("balanced", "auc", "accuracy", "ap", "brier")
    signal_keys = [*RIVALS, "ginmean"]
    display = dict(sources=hashes, labels=LABELS, n=n, positive=pos, positive_pct=100*pos/n,
                   majority_pct=majority, n_weeks=len(main["week_bins"]), counts=counts,
                   means_pct=vals, full_minus_time_pp=pair, seconds=elapsed, main=main["contrasts"],
                   primary=result["primary"], groups={m: main[m] for m in ("graph", "all_rivals")},
                   four_weeks={m: result["sensitivity"][m] for m in ("graph", "all_rivals")})
    lines = ["# 论坛回复预测的完整数表", "",
             "由[汇总脚本](../../scripts/forum_summary.py)从[留出结果](results.json)、[训练汇总](training.json)、"
             "[逐次训练记录](trials.jsonl)和[封存凭据](receipts.json)生成。"
             "[周汇总](weekly.json)供独立复算。未重测，没有剔除方法。", "",
             "## 留出结果", "",
             f"留出 {n:,} 棵树，其中 {pos:,} 棵在接下来 24 小时新增至少 16 条回复，占 {100*pos/n:.3f}%。"
             f"留出集中较多一类占 {majority:.3f}%。常数模型按验证集选类别。"
             "平衡准确率是正、负两类召回率的平均。AUROC 衡量将正例排在负例之前的能力，平分计一半。"
             f"{cls}与 AUROC 共同决定主判。AP 表示平均精确率。除 Brier 分数外均为百分数，Brier 越低越好。", "",
             "报告各模型单独预测的均值 ± 训练编号间样本标准差。神经网络和树模型各用八个新编号。"
             "逻辑回归和常数为确定性基线，各一份。GIN-mean 仅作机制对照。", ""]
    print_table(lines, ["模型", "平衡准确率", "AUROC", "准确率", "AP", "Brier"],
                [[LABELS[k], *[group(m, perf[k]) for m in metrics]] for k in LABELS])
    for section, label in (("main", "按单周重抽的主判"), ("sensitivity", "每四周一组的敏感性描述")):
        block = result[section]
        comp = block["contrasts"]
        lines += ["## "+label, "",
                  f"按文章发表周分成 {len(block['week_bins'])} 个非空簇，重抽 {block['draws']:,} 次。"
                  "下表为 GIN 减对手的百分点差［双侧 95% 区间］。区间取预设外包络，"
                  "单项未经多重校正。先用未舍入数值判定，再显示到千分之一点。", ""]
        headers = ["对手", cls, "AUROC"]
        if section == "main":
            headers.append("两项都达标")
        rows = []
        for name in signal_keys:
            row = [LABELS[name]]+[intervals(comp[name][k]) for k in keys]
            if section == "main":
                row.append("仅描述" if name == "ginmean" else ("是" if passed[name] else "否"))
            rows.append(row)
        print_table(lines, headers, rows)
    lines += ["## 配置、参数量与用时", "",
              "选型表按验证集 AUROC 从固定列表择优。筛选为两个编号的均值，"
              "确认是新编号各自最佳轮的验证均值。逻辑回归及常数用原来的确定性拟合，"
              "没有重复独立训练。神经模型列可训练参数量，逻辑回归含截距，树列实际叶数均值。"
              "边界列按各自候选范围标出最小或最大值。两档 dropout 任何取值都是边界。", ""]
    budget = []
    for k in LABELS:
        info = train["panel"][k]
        sel = info["selection"]
        chosen = [r for r in trials if r["model"] == k and r["selected"]]
        need(len(chosen) == info["n_final"] == (1 if k in FIXED else 8))
        need(all(r["config"] == sel["config"] and r["reload_exact"] for r in chosen))
        edges = "、".join(f"{v} {'下限' if edge == 'min' else '上限'}" for v, edge in sel["edges"].items()
                         if edge in ("min", "max")) or "无"
        size = (f"{mean(r['leaves'] for r in chosen):,.1f} 叶" if k in ("full", "time")
                else f"{info['parameters']:,}")
        v = sel["mean_auc"][sel["index"]]*100
        later = "沿用" if k in FIXED else f"{100*info['val_mean_auc']:.3f}"
        budget.append([LABELS[k], settings(k, sel["config"]), edges, size, f"{v:.3f}", later,
                       f"{info['mean_fit_seconds']:.2f}", f"{info['seconds_over_grid']:.2f}"])
    print_table(lines, ["方法", "选中配置", "边界", "参数或叶数", "筛选 V AUROC (%)", "确认 V AUROC (%)",
                        "入选模型平均拟合秒数", "全部拟合秒数之和"], budget)
    lines += ["最后一列包括筛选与确认，拟合用时含训练中验证，止于重载前。多进程同时运行，"
              "不能直接相加当作墙钟时间，也不能用来比较能耗。时间从登记开始，均为 UTC。", ""]
    names = (("筛选", "screen-start", "screen-done"), ("确认", "confirm-start", "confirm-done"),
             ("登记至冻结", "registered", "frozen"), ("留出推理", "infer-start", "infer-done"),
             ("登记至评分", "registered", "results"))
    print_table(lines, ["环节", "开始", "结束", "经过秒数"],
                [[title, utc(events[x]["ns"]), utc(events[y]["ns"]), f"{timing(events,x,y):.2f}"]
                 for title, x, y in names])
    lines += ["## 解释范围", "",
              f"完整表格模型减仅时间模型，{cls}差 {pair[keys[0]]:+.3f} 点，AUROC 差 {pair['auc']:+.3f} 点。"
              "这是分别选型后的描述性差异。两个模型共享时间输入，完整模型额外有父子关系和结构统计。"
              "差值无法单独归因于某个字段。GIN-mean 已经有节点度等输入。即使两者表现相近，也不能据此断言计数无用。", "",
              "每个模型的候选均值、最终训练编号、阈值及最佳轮见[训练汇总](training.json)。"
              "逐项校验见[训练试次](trials.jsonl)。主判规则和复核范围见[冻结方案](../../tasks/05a-forum-gin.md)。"]
    return "\n".join(lines)+"\n", display


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    table, summary = make(args.folder)
    args.out.mkdir(mode=0o700)
    with (args.out/"tables.md").open("x", encoding="utf-8", newline="\n") as f:
        f.write(table)
    with (args.out/"display.json").open("x", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)
        f.write("\n")
