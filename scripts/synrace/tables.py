"""只读复算通过的匿名报告，生成可以在仓库逐条核对的数表。"""
from __future__ import annotations

import csv
import io
import sys

from .common import (RIVALS, SPLITS, TASKS, TRAD, allow_only, check, date,
                     fetch, filehash, label, record, write)
from .recording import check_record, finish, location, stamp
from .report_io import reports_for

NAME = dict(gin0="GIN-0", gineps="GIN-ε", gcn="GCN", sage="GraphSAGE", gat="GAT", pna="PNA",
            wl="WL 核 SVM", svm="局部统计 SVM", tree="LightGBM")
TOPIC = dict(M="红成员个数", R="红成员比例", B2="两层组合", B3="三层组合")
SIZE = dict(small="64 对", full="1,024 对")
SPLIT = dict(held="同规模", large="更多组")
GINS = ("gin0", "gineps")
FIELDS = dict(margin="差值", whole_pair="整对", intervals="区间", holm="多重检验",
              unrestricted="受限")


def pct(value):
    return f"{100*value:.3f}"


def gap(value):
    return f"{100*value:+.3f}"


def lst(fields):
    return "、".join(NAME[f] for f in fields) or "无"


def gate(c):
    if c["passes"]:
        return "全部通过"
    return "未过" + "、".join(FIELDS[k] for k in c["failed"])


def table(data):
    first = [
        "# 05e · 四项任务与九种模型的完整比较",
        "",
        "表中准确率均以百分数计，差值以百分点计。训练量按图对计，另有四分之一数量的验证对。"
        "同规模为 14、16、18 组，更多组为 22、24、26 组。每种留出各 256 对。"
        "小档为 8 个互不重叠的子样本，每包两个神经确认种子。大档为一份训练样本和五个种子。"
        "确定性方法每包一次。整对正确要求同一模型把正负两张都答对。",
        "",
        "按[预登记](../../tasks/05e-gin-synthetic-race.md)给两种 GIN 各自保留七个对照。"
        "名次按未四舍五入的单图准确率计算。单图差为各版 GIN 减最高的非 GIN 成绩。"
        "各项门槛、近似区间和分层局限见任务书。"
        "原始数值见 [scores.json](scores.json) 的 cells 和 claims。",
        "",
        "|任务|训练|留出|最高者|最高值|最高非 GIN|GIN-0 差|GIN-ε 差|",
        "|---|---:|---|---|---:|---|---:|---:|"]
    rest = []
    for task in TASKS:
        for size in SIZE:
            for part in SPLITS:
                key = f"{task}/{size}/{part}"
                cell = data["cells"][key]
                rows = cell["results"]
                def acc(a):
                    return rows[a]["accuracy"]["mean"]
                top_value = max(acc(a) for a in RIVALS)
                opponents = [a for a in RIVALS if acc(a) == top_value]
                claims = {a: data["claims"][key+"/"+a] for a in GINS}
                first.append(f"|{task}|{SIZE[size]}|{SPLIT[part]}|{lst(cell['first'])}|"
                             f"{pct(acc(cell['first'][0]))}|{lst(opponents)} {pct(top_value)}|"
                             f"{gap(claims['gin0']['min_gap'])}|{gap(claims['gineps']['min_gap'])}|")
                rest += ["", f"## {task} {TOPIC[task]} · {SIZE[size]} · {SPLIT[part]}", "",
                         "|名次|模型|单图正确|整对正确|只对一张|全错|诊断受限|",
                         "|---:|---|---:|---:|---:|---:|---|"]
                for name in cell["order"]:
                    score = rows[name]
                    rest.append(f"|{score['rank']}|{NAME[name]}|{pct(acc(name))}|"
                                f"{pct(score['pair']['mean'])}|{pct(score['one_right'])}|"
                                f"{pct(score['both_wrong'])}|{'是' if score['limited'] else '否'}|")
                rest += ["", "|主角|最小单图差|最小整对差|最低区间下界|Holm p|结果|",
                         "|---|---:|---:|---:|---:|---|"]
                for name, claim in claims.items():
                    rest.append(f"|{NAME[name]}|{gap(claim['min_gap'])}|"
                                f"{gap(claim['min_pair_gap'])}|{gap(claim['min_low'])}|"
                                f"{claim['holm_p']:.6g}|{gate(claim)}|")
    notes = ["", "以下逐格列出四舍五入至三位小数的结果。最小单图差、最小整对差和最低区间下界"
             "分别在七个对手中取最小值，可能对应不同对手。"
             "诊断受限指预先登记的训练或搜索限制，不改变实际名次。"
             "确认种子、包间波动、变体和对每家单独的差值见[明细](scores.json)。",
             "", "检验结果中的差值、整对、区间、多重检验和受限分别指至少 2 点的差值、"
             "整对严格领先、每个双侧 95% 区间下界为正、32 项 Holm 校正后 p 不超过 0.05、"
             "主角和七个对手均无达到阈值的诊断限制。"]
    return ("\n".join(first+notes+rest)+"\n").encode()


def to_csv(rows):
    buf = io.StringIO()
    csv.writer(buf, lineterminator="\n").writerows(rows)
    return buf.getvalue().encode("utf-8-sig")

def details(scores, meta):
    by_pair = [["任务", "训练档", "留出", "主角", "对手", "单图差（点）", "整对差（点）",
                "区间下界（点）", "区间上界（点）", "标准误（点）", "行方差项", "列方差项",
                "自由度", "单侧p", "七者最大p", "32项Holm校正p", "受限者", "整项规则"]]
    for key, claim in scores["claims"].items():
        t, size, p, a = key.split("/")
        for other, c in claim["comparisons"].items():
            by_pair.append([t, size, p, NAME[a], NAME[other], *[c[k]*100 for k in
                            ("gap", "pair_gap", "lower", "upper", "se")], c["U"], c["V"], c["df"],
                            c["one_sided_p"], claim["intersection_p"], claim["holm_p"],
                            lst(claim["restricted"]), gate(claim)])
    variant = [["任务", "训练档", "留出", "模型", "变体", "图对数", "单图正确率（%）", "整对正确率（%）"]]
    trials = [["任务", "训练档", "留出", "模型", "抽样包", "运行编号", "格号", "训练图数",
               "验证图数", "训练准确率（%）", "验证准确率（%）", "单图正确率（%）", "整对正确率（%）"]]
    for key, cell in scores["cells"].items():
        t, size, p = key.split("/")
        for a, m in cell["results"].items():
            av, pv = (m[v]["by_variant"] for v in ("accuracy", "pair"))
            for j, (x, y) in enumerate(zip(av, pv, strict=True)):
                variant.append([t, size, p, NAME[a], j, 256//len(av), 100*x, 100*y])
            bags = range(8) if size == "small" else [8]
            for i, b in enumerate(bags):
                rec = meta[label(t, b)][a]
                inputs = [rec] if a in TRAD else rec["confirm"]
                for j, model in enumerate(inputs):
                    tr, va = rec["t_size"], rec["v_size"]
                    trials.append([t, size, p, NAME[a], b, model["seed"], rec["chosen"], tr, va,
                                   100*model["train"]/tr, 100*model["valid"]/va,
                                   100*m["accuracy"]["model_values"][i][j],
                                   100*m["pair"]["model_values"][i][j]])
    check(len(by_pair) == 225 and len(variant) == 721 and len(trials) == 1225, "table counts")
    return {"comparisons.csv": to_csv(by_pair), "variants.csv": to_csv(variant),
            "model-scores.csv": to_csv(trials), "tables.md": table(scores)}


def main():
    s, d, rev = location()
    token, = sys.argv[1:]
    v = check_record(s, "verified", token)
    sc = check_record(s, "scored", v["scored_sha"])
    stamp_doc = stamp("published", rev)
    out = reports_for(s, ("comparisons.csv", "variants.csv", "model-scores.csv",
                          "tables.md", "index.json"))
    allow_only(d, s/"run1", [s/"run1"/"published.json"])
    second = fetch(out/"recheck.json", v["audit_sha"])
    training = fetch(out/"training.json", sc["training_sha"])
    scores = fetch(out/"scores.json", sc["scores_sha"])
    meta = fetch(out/"fit-records.json", training["files"]["fit-records.json"])
    check(second["scored"] == sc and second["stats"]["passed"] == scores["passed"] and
          second["stats"]["max_abs"] < 1e-9 and second["stats"]["contrasts"] == 224,
          "recheck mismatch")
    files = dict(training["files"])
    files.update({"training.json": sc["training_sha"], "scores.json": sc["scores_sha"],
                  "prediction-audit.json": sc["prediction_receipt"], "recheck.json": v["audit_sha"]})
    for path, sha in files.items():
        check(filehash(out/path) == sha, "report integrity")
    for path, contents in details(scores, meta).items():
        files[path] = write(out/path, contents)
    meta = dict(code=rev, protocol=stamp_doc["spec"], verified=token, created=date(), files=files,
                verified_receipt=v)
    stamp_doc.update(index=record(out/"index.json", meta), verified=token)
    finish(s, stamp_doc)


if __name__ == "__main__":
    main()
