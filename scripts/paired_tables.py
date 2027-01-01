"""中文主表及机器可读明细。保留所有对手、失训标志和未过线结果。"""
from __future__ import annotations

import csv
import io

from jointcount.metrics import GINS, RIVALS, SIZES
from jointcount.spec import ALL, CLASSIC
from synrace.common import NEURAL

NAME = dict(zip(ALL, ("GIN-0", "GIN-ε", "GCN", "GraphSAGE", "GAT", "PNA", "WL 核",
                      "统计 SVM", "LightGBM", "联合 SVM"), strict=True))
SIZE = {"small": "64", "full": "1,024"}
SPLIT = {"same": "同规模", "larger": "更多组", "capacity": "新容量", "swap": "换配对"}
WHY = dict(gap="不足 2 点", whole="整对", interval="区间", holm="校正", unrestricted="受限")


def names(items):
    return "、".join(NAME[k] for k in items) or "无"


def cell(label):
    task, size, split = label.split("/")
    return f"{task} · {SIZE[size]} · {SPLIT[split]}"


def csv_data(rows):
    fp = io.StringIO()
    writer = csv.writer(fp, lineterminator="\n")
    writer.writerows(rows)
    return fp.getvalue()


def tables(study, summary):
    lines = [f"# {study} · 完整排名与整对准确率", "",
             "[解读](summary.md) · [拟合诊断](training.md) · [所有配对比较](comparisons.csv) · "
             "[每个确认模型](scores.csv) · [方法和复核](REPRODUCE.md)", "",
             "场景依次给出题目、每包训练图对数与留出类型。单图和整对按包、模型、图对等权。"
             "整对按一次预测中正负两张全对计分。最高值按未舍入单图均值排位，并列全列。"
             "每项差距都取该版 GIN 减单图均值最高的非 GIN 模型，单位为百分点。", "",
             "|场景|GIN-0 %|GIN-ε %|最高 %|单图第一|非 GIN 最高|GIN-0 差|GIN-ε 差|",
             "|---|---:|---:|---:|---|---|---:|---:|"]
    for label, c in summary["cells"].items():
        x = c["results"]
        p, q, r = [100*x[k]["accuracy"] for k in (*GINS, c["top_non_gin"][0])]
        lines.append(f"|{cell(label)}|{p:.3f}|{q:.3f}|{max(p,q,r):.3f}|{names(c['first'])}|"
                     f"{names(c['top_non_gin'])}|{p-r:+.3f}|{q-r:+.3f}|")
    lines += ["", "## 所有模型", "",
              "每格为单图正确率 / 整对正确率，单位为 %。星号表示该模型在这一训练档触发拟合或选参限制。"
              "含星号的分数照常入表。", ""]
    for split in dict.fromkeys(k.split("/")[-1] for k in summary["cells"]):
        labels = [k for k in summary["cells"] if k.endswith("/"+split)]
        lines += ["### "+SPLIT[split], "",
                  "|模型|"+"|".join(cell(k).rsplit(" · ", 1)[0] for k in labels)+"|",
                  "|---|"+"---:|"*len(labels)]
        for k in ALL:
            values = []
            for label in labels:
                x = summary["cells"][label]["results"][k]
                values.append(f"{x['accuracy']*100:.3f} / {x['pair']*100:.3f}"+
                              ("＊" if x["limited"] else ""))
            lines.append("|"+NAME[k]+"|"+"|".join(values)+"|")
        lines.append("")
    lines += ["## 每版 GIN 对全部八个对手", "",
              "最小差、整对最小差和区间最低下界分别取所有对手中的最小值，可能对应不同模型。"
              "p 为单侧检验最大值，Holm 在本次预登记的全部主张上校正。"
              "受限指相关拟合或搜索受限，不代表该模型被剔除。", "",
              "|场景|版本|最小差|整对最小差|最低下界|p|Holm|受限者|未过条件|",
              "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for key, row in summary["claims"].items():
        label, model = key.rsplit("/", 1)
        fail = "、".join(WHY[k] for k in row["failed"]) or "全部通过"
        lines.append(f"|{cell(label)}|{NAME[model]}|{100*row['min_gap']:+.3f}|"
                     f"{100*row['min_pair_gap']:+.3f}|{100*row['min_lower']:+.3f}|"
                     f"{row['p']:.4g}|{row['holm']:.4g}|{names(row['restricted'])}|{fail}|")
    return "\n".join(lines)+"\n"


def comparisons(summary):
    rows = [["task", "training_pairs", "split", "gin", "rival", "gin_accuracy_pct", "rival_pct",
             "delta_pp", "pair_delta_pp", "ci95_low_pp", "ci95_high_pp",
             "p_one_sided", "claim_holm", "gin_limited", "rival_limited"]]
    for label, claim in summary["claims"].items():
        task, size, split, g = label.split("/")
        cell_rows = summary["cells"][label.rsplit("/", 1)[0]]["results"]
        for r in RIVALS:
            data = claim["tests"][r]
            rows.append([task, 64 if size == "small" else 1024, split, g, r,
                         100*cell_rows[g]["accuracy"], 100*cell_rows[r]["accuracy"],
                         *[v*100 for v in (data["gap"], data["pair_gap"], data["lower"], data["upper"])],
                         data["p"], claim["holm"], cell_rows[g]["limited"], cell_rows[r]["limited"]])
    return csv_data(rows)


def scores(summary, records):
    rows = [["task", "training_pairs", "split", "model", "package", "seed", "grid", "train_pct",
             "valid_pct", "accuracy_pct", "pair_pct", "status", "best_tick", "parameters",
             "model_sha256"]]
    for name, group in summary["cells"].items():
        task, size, split = name.split("/")
        for a in ALL:
            stats = group["results"][a]
            for index, b in enumerate(SIZES[size]):
                family = records[f"{task}-{b}"][a]
                candidates = family["confirm"] if a in NEURAL else (family,)
                for ix, model in enumerate(candidates):
                    rows.append([task, family["t_size"]//2, split, a, b, model["seed"], family["chosen"],
                                 100*model["train"]/family["t_size"], 100*model["valid"]/family["v_size"],
                                 100*stats["by_model"][index][ix], 100*stats["pair_by_model"][index][ix],
                                 model.get("reason", "classic"), model.get("best_tick", ""),
                                 model.get("parameters", ""), model["model_sha"]])
    return csv_data(rows)


def training(frozen, study, tuning):
    lines = [f"# {study} · 拟合与选参诊断", "",
             "下面只用训练包和验证包。原色最佳、加度最佳均为各包各自四格中验证最高正确率的平均，"
             "用于查选择偏好。它们都受验证选优影响。原色一栏带 † 的格子只检查同色退化。"
             "低拟合表示确认模型在选中轮的训练正确率 ≤52%。末段表示耗尽预算且最佳点在最后几次。"
             "两种标记单独统计，任一达到一半即标记该训练档受限。", "",
             "|题目|对数|模型|原色最佳 %|加度最佳 %|加度差|入选格|低拟合|末段|受限|",
             "|---|---:|---|---:|---:|---:|---|---:|---:|---|"]
    for key, x in tuning.items():
        task, size, a = key.split("/")
        row = frozen["constraints"][task+"/"+size][a]
        mark = "" if x["raw_eligible"] else "†"
        grid = " ".join(map(str, row["selected"]))
        lines.append(f"|{task}|{SIZE[size]}|{NAME[a]}|{100*x['raw']:.3f}{mark}|{100*x['degree']:.3f}|"
                     f"{100*x['degree_minus_raw']:+.3f}|{grid}|{row['low_train']}/{row['total']}|"
                     f"{row['late']}/{row['total']}|{'是' if row['limited'] else '否'}|")
    lines += ["", "格子 0–3 用原色，4–7 额外加度。每四格依次为求和配 BN、求和配 LN、均值配 BN、"
              "均值配 LN。BN 和 LN 搭配的初始学习率分别是 0.003 和 0.001。"
              "求和除以 100，均值除以节点数。", "", "## 经典方法", "",
              "|题目|对数|模型|入选格|搜索边界限制份数|受限|", "|---|---:|---|---|---:|---|"]
    for name, flags in frozen["constraints"].items():
        task, size = name.split("/")
        for a in CLASSIC:
            row = flags[a]
            grid = " ".join(map(str, row["selected"]))
            lines.append(f"|{task}|{SIZE[size]}|{NAME[a]}|{grid}|{row['limited_count']}/"
                         f"{row['packages']}|{'是' if row['limited'] else '否'}|")
    return "\n".join(lines)+"\n"
