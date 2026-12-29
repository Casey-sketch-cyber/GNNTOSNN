"""在服务器从已经复核的汇总表生成中文排名、作者对照与区间图。"""
from fractions import Fraction
from hashlib import sha256
from html import escape
import math
import os
from pathlib import Path
from statistics import fmean, median
from string import Template
import sys

from author_verify_b import (BASE, METHODS, NETS, RIVALS, data_file, require,
                             verify_reports)
from author_verify_a import verify as verify_replication

HERE = Path(__file__).resolve().parent
KEYS = {"rb": "二分类", "r5": "五分类"}
NICK = dict(gin="调优 GIN", original="原四格 GIN", gcn="GCN", gat="GAT", sage="GraphSAGE",
            pna="PNA", gated="GatedGCN", gt="图 Transformer", wl="WL 子树核", oa="WL 交集核",
            tree="LightGBM", svm="结构 SVM")
STATES = dict(stable="调优 GIN 稳定第一", behind="调优 GIN 均值落后",
              unresolved="调优 GIN 均值第一，证据不足以确认稳定领先",
              tie="调优 GIN 并列第一")
REASON = dict(cap="训练上限", training="训练不足", C="C 边界", gamma="γ 边界")
SECTION = {"rb": "REDDIT-BINARY", "r5": "REDDIT-MULTI-5K"}


def fmt(x, d=2, signed=False):
    y = float(x)
    prefix = "+" if signed and y > 0 else "−" if y < 0 else ""
    s = f"{abs(y):.{d}f}"
    if y and float(s) == 0:
        s = f"{abs(y):.2g}"
    return prefix+s


def point(x, d=2):
    return fmt(x, d, True)


def compact_names(names):
    return "、".join(NICK[m] for m in names) or "无"


def numerators(counts):
    def one(row):
        matrix = row["confusion"]
        return Fraction(sum(line[i] for i, line in enumerate(matrix)), sum(map(sum, matrix)))
    return {m: sum(sum(map(one, fold[m]))/len(fold[m]) for fold in counts)*10 for m in METHODS}


def rank(scores, m):
    return 1+sum(scores[r] > scores[m] for r in (RIVALS if m == "original" else ("gin", *RIVALS)))


def render(chart, section):
    start, end = "<!-- BEGIN "+section+" -->", "<!-- END "+section+" -->"
    before, template = chart.split(start)
    part, after = template.split(end)
    return before+"$"+section.lower()+"_content"+after, part


def computed(score, key):
    table = score["evaluated"][key]
    values = numerators(score["counts"][key])
    order = table["ordered"]
    require(order == sorted(("gin", *RIVALS), key=values.get, reverse=True), "图表排序")
    for m in METHODS:
        require(abs(float(values[m])-table["table"][m]["accuracy"]) < 1.e-9, "显示均值")
    return table, values, order


def one_panel(template, row_template, score, k, extent):
    table, values, order = computed(score, k)
    pair = table["paired"]
    lines = []
    for m in (*order, "original"):
        role = "base" if m == "gin" else "reference" if m == "original" else ""
        if m in table["winners"]:
            role += " leader"
        if m == "gin":
            lo = hi = val = 0.
            annotation, interval, desc = "基准", "—", "调优 GIN"
        else:
            item = pair[m]["accuracy"]
            lo, hi, val = item["low"], item["high"], item["mean"]
            require(abs(val-float(values["gin"]-values[m])) < 1.e-9 and
                    -extent <= lo <= val <= hi <= extent, "图表范围")
            annotation = point(val)
            interval = f'[{point(lo)}, {point(hi)}]'
            desc = "调优 GIN 减该模型 "+annotation+" 个百分点，区间 "+interval
            role += " above" if lo > 0 else " below" if hi < 0 else " uncertain"
        row = dict(name=NICK[m], position="参" if m == "original" else str(rank(values, m)),
                   acc=fmt(values[m]), style=role.strip(), gap=annotation,
                   interval=interval, description=escape(desc, quote=True),
                   left=50+50*lo/extent, location=50+50*val/extent, length=50*(hi-lo)/extent)
        lines.append(Template(row_template).substitute(row))
    choices = score["diagnostics"][k]["gin"]["choices"]
    old = sum(i < 4 for i in choices)
    summary = STATES[table["status"]]
    if table["status"] == "behind":
        gap = float(values[order[0]]-values["gin"])
        summary = compact_names(table["winners"])+" 均值第一，调优 GIN 低 "+fmt(gap)+" 个百分点"
    if table["status"] == "unresolved" and table["lower_bound_nonpositive"]:
        summary += " · "+str(len(table["lower_bound_nonpositive"]))+" 个区间下界不大于零"
    if table["limited"]:
        summary += " · "+str(len(table["limited"]))+" 个模型触发调参或训练限制"
    note = f"十折中，调优 GIN 有 {old} 折选中原版，{10-old} 折选中定制配置。"
    return Template(template).substitute(key=k, label=KEYS[k], hide="" if k == "rb" else "hidden",
                                         status=escape(summary), selection=note,
                                         row_content="".join(lines), extent=extent)


def chart(a, score, demo=False):
    doc = (HERE/"author_chart.html").read_text(encoding="utf-8")
    doc, dataset = render(doc, "DATASET")
    dataset, row = render(dataset, "ROW")
    doc, paper = render(doc, "PAPER")
    max_distance = max(abs(test["accuracy"][endpoint]) for k in KEYS
                       for test in score["evaluated"][k]["paired"].values()
                       for endpoint in ("low", "high"))
    extent = max(1, math.ceil(max_distance*1.07))
    panels, peaks, ranks = [], [], {}
    for k in KEYS:
        info = a["results"][k]
        cell = info["cells"][info["selected"]]
        peaks.append(Template(paper).substitute(
            label=KEYS[k], reported=fmt(info["paper_tenths"][0]/10, 1),
            observed=fmt(cell["mean"]), delta=point(cell["mean_delta"]), epoch=cell["epoch"]))
        panels.append(one_panel(dataset, row, score, k, extent))
        ranks["rank_"+k] = rank(numerators(score["counts"][k]), "gin")
    out = Template(doc).substitute(**ranks, dataset_content="".join(panels),
                                   paper_content="".join(peaks))
    require(out.count('role="row"') == 26 and out.count('class="mark"') == 24
            and "BEGIN " not in out and "http" not in out, "图表缺行或存在外链")
    if demo:
        out = out.replace("<h3>", "<h3>合成排版预览 · ")
    return out

def preamble(a):
    lines = [
        "# 05c · 两套 Reddit 图分类的完整结果",
        "",
        "## A　按作者方法复现",
        "",
        "按[原文第 7 节和表 1](https://arxiv.org/pdf/1810.00826#page=10)对照。"
        "每格以十折验证平均最高的共同轮为准。各项均为百分数，差值用百分点。"
        "粗体标注按[配置顺序](../../tasks/05c-gin-author.md)选中的格。"
        "原文未交付逐折记录。这里同时列分母为 10 的总体标准差和分母为 9 的样本标准差。",
        "",
        "[匿名曲线计数](replication-counts.json) · [复现汇总](replication.json) · "
        "[独立复算](check-replication.json) · [训练回执](curves.json)",
        "",
        "| 任务 | 格 | 批量 | 输出丢弃 | 共同轮次 | 验证均值 | 总体标准差 | 样本标准差 | 论文均值 | 本次减论文 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k, name in KEYS.items():
        info = a["results"][k]
        for r in info["cells"]:
            label = fmt(r["mean"], 4)
            if r["cell"] == info["selected"]:
                label = "**"+label+"**"
            lines.append(f'| {name} | {r["cell"]} | {r["batch"]} | {r["dropout"]:.1f} | '
                         f'{r["epoch"]} | {label} | {r["sd_population"]:.4f} | '
                         f'{r["sd_sample"]:.4f} | {info["paper_tenths"][0]/10:.1f} | '
                         f'{point(r["mean_delta"], 4)} |')
    lines += ["", "### 与论文印刷数值的比较", "",
              "按每库选中的配置，未舍入的均值差绝对值不超过 1 个百分点记为数值接近。"
              "后三列逐项比较保留一位小数后的印刷值，不据此判定统计等效。", "",
              "| 任务 | 原文均值 ± 标准差 | 数值接近 | 均值相同 | 总体标准差相同 | 样本标准差相同 |",
              "|---|---:|---:|---:|---:|---:|"]
    for k, name in KEYS.items():
        info = a["results"][k]
        r = info["cells"][info["selected"]]
        paper = " ± ".join(fmt(n/10, 1) for n in info["paper_tenths"])
        matches = ["是" if r[flag] else "否" for flag in
                   ("close", "mean_matches", "sd_population_matches", "sd_sample_matches")]
        lines.append("| "+" | ".join([name, paper, *matches])+" |")
    lines += ["", "### 各格共同轮的十折正确数", "",
              "| 任务 | 格 | "+" | ".join("折 "+str(i) for i in range(10))+" |",
              "|---|"+"---:|"*11]
    for k, name in KEYS.items():
        for r in a["results"][k]["cells"]:
            values = [str(h)+"/"+str(n) for h, n in zip(r["hits"], r["n"], strict=True)]
            lines.append(f'| {name} | {r["cell"]} | '+" | ".join(values)+" |")
    lines += ["", "两套实验的分折、用来选轮的数据及训练预算不同，不能直接用 A 的验证峰值减 B 的外测均值。",
              "", "## B　各家分别调优后的外测", "",
              "[分折](partition.json) · [配置与入选记录](fitted.json) · "
              "[二分类轨迹](trials-rb.json) · [五分类轨迹](trials-r5.json) · "
              "[训练复算](check-fitted.json) · [无标签预测回执](predicted.json) · "
              "[计分与匿名计数](scored.json) · [统计复算](check-scored.json)", "",
              "每折先平均三个复训种子的准确率，经典方法每折一份。沿用十折等权平均，不做预测集成。"
              "八格中按验证选一的 GIN 为调优主角，原四格 GIN 只在作者四套里按同一验证规则选择。"
              "同格复用结果。参照不参与排序，不事后换主角。B 的原版允许早停，训练图也少一折。", "",
              "差值统一为调优 GIN 减同一对手，单位为百分点。"
              "区间为按十个配对折差和各折最大外测量与训练量比值计算的近似 95% 修正区间。"
              "各区间分开解释。训练折重叠，不代表十项同时覆盖。"
              "各模型胜平负从调优 GIN 的角度统计。类别等权和签名组等权仅供敏感性检查。"]
    return lines


def rank_lines(k, doc):
    result, values, order = computed(doc, k)
    top = result["winners"]
    lines = ["", "### "+SECTION[k]+" · "+STATES[result["status"]], "",
             "均值第一为 **"+compact_names(top)+"**。最高的非 GIN 方法为 **"+
             compact_names(result["other_best"])+"**。如果只把参赛 GIN 换成原四格参照，"
             f'参照的描述性名次是第 {rank(values, "original")} 名。', "",
             "| 名次 | 模型 | 准确率 | 折间标准差 | 类别等权 | 签名等权 | GIN 减该模型 | 修正区间 | 胜 / 平 / 负 |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in (*order, "original"):
        r = result["table"][m]
        which = "参照" if m == "original" else str(rank(values, m))
        name = NICK[m]
        if m == "gin" or m in top:
            name = "**"+name+"**"
        label = f'| {which} | {name} | {r["accuracy"]:.4f} | {r["sd"]:.4f} | '
        label += f'{r["balanced"]:.4f} | {r["group"]:.4f} | '
        if m == "gin":
            lines.append(label+"基准 | — | — |")
        else:
            p = result["paired"][m]["accuracy"]
            lines.append(label+f'{point(p["mean"], 4)} | [{point(p["low"], 4)}, '
                         f'{point(p["high"], 4)}] | {p["wins"]} / {p["ties"]} / {p["losses"]} |')
    lines += ["", f'最大外测量与训练量之比为 {result["ratio_max"]:.6f}。'
              f'差值下界不大于零的对手共 {len(result["lower_bound_nonpositive"])} 个'
              + ("，包括"+compact_names(result["lower_bound_nonpositive"]) if result["lower_bound_nonpositive"] else "")+"。"
              + ("触发训练或网格限制的模型为"+compact_names(result["limited"])+"。"
                 if result["limited"] else "未触发训练或网格边界限制。"),
              "", "#### 十折准确率", "",
              "| 模型 | "+" | ".join("折 "+str(i) for i in range(10))+" |",
              "|---|"+"---:|"*10]
    for m in (*order, "original"):
        scores = result["table"][m]["folds"]
        lines.append("| "+NICK[m]+" | "+" | ".join(fmt(x, 3) for x in scores)+" |")
    return lines


def diagnostics(k, fit, doc, checked):
    folds, info = fit["datasets"][k], fit["diagnostics"][k]
    choices = info["gin"]["choices"]
    lines = ["", "#### 选参和限制", "",
             f'主角有 {sum(i < 4 for i in choices)} 折选中作者配方，'
             f'{sum(i >= 4 for i in choices)} 折选中定制配方。'
             "格号从 0 开始。下列训练、验证列是已选配置各复训模型的等权均值。"
             "训练不足次数只对神经网络判定。触顶次数按各自上限及所选轮计算。"
             "两端列为 C 和 γ 倍率分别选中最小值与最大值的折数。", "",
             "| 模型 | 折 0–9 入选格 | 训练 | 验证 | 选中轮中位 | 停止轮中位 | 触顶 | 不足 | C 两端 | γ 两端 | 限制 |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    _, _, order = computed(doc, k)
    for m in (*order, "original"):
        rows = [r for fold in folds for r in fold["selected"][m]]
        def level(field, size):
            return fmean(100*r[field]/fold[size] for fold in folds for r in fold["selected"][m])
        r = info[m]
        flags = "、".join(REASON[t] for t in r["limited"]) or "无"
        ends = [" / ".join(map(str, r[t])) or "—" for t in ("c_low_high", "gamma_low_high")]
        med = [f"{median(z[t] for z in rows):g}" for t in ("best", "epochs")]
        if m in ("wl", "oa", "svm"):
            med = ["—", "—"]
        cap = f'{r["cap"]}/{len(rows)}' if m not in ("wl", "oa", "svm") else "—"
        weak = f'{r["weak"]}/{len(rows)}' if m not in BASE else "—"
        line = [NICK[m], " ".join(map(str, r["choices"])), fmt(level("train_hits", "nt"), 3),
                fmt(level("hits", "nv"), 3), *med, cap, weak, *ends, flags]
        lines.append("| "+" | ".join(line)+" |")
    lines += ["", "#### 实际拟合成本", "",
              "每轮更新数按[训练规程](../../tasks/05c-race.md)确定。"
              "下表累加全部筛选和复训的程序计时。原四格的额外复训计入 GIN。"
              "经典方法为每格拟合计时，不含特征矩阵准备。并发进程用时之和并非实际等待时长。", "",
              "| 模型 | 拟合次数 | 神经梯度更新 | 确认模型参数量范围 | 累计计时（小时） |",
              "|---|---:|---:|---:|---:|"]
    for m in NETS+BASE:
        params = [r["parameters"] for f in folds for r in f["selected"][m]] if m in NETS else []
        param_range = (f"{min(params):,}–{max(params):,}" if min(params) != max(params) else
                       f"{params[0]:,}") if params else "—"
        steps = f'{checked["updates"][k][m]:,}' if m in NETS else "—"
        fits = checked["by_method"][k][m]
        sec = checked["summed_seconds"][k][m]
        lines.append(f"| {NICK[m]} | {fits} | {steps} | {param_range} | {sec/3600:.3f} |")
    return lines

def paired_gin(k, fit, doc, records):
    result, _, _ = computed(doc, k)
    other = result["other_best"][0]
    lines = ["", "#### GIN 两种选择与最高均值对手", "",
             "只在 V 上比较前四个原版格与后四个定制格。主角按照已经登记的优先次序从全部八格选择。"
             "原四格和主角的外测准确率各自取三个确认结果等权平均。"
             "若非 GIN 最高均值有并列，下面仅以登记顺序第一个作逐折展示。", "",
             f"| 折 | 训练 / 验证 / 外测图 | V 原格最佳 | V 定制最佳 | 主角格 | 原四格外测 | 主角外测 | "
             f'{NICK[other]} 外测 | 主角减对手 |',
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, fold in enumerate(fit["datasets"][k]):
        r = records[f"{k}-{i}-gin"]["result"]["rows"][:8]
        selected = fold["selected"]
        def pick(seq):
            return min(seq, key=lambda v: (-v["hits"], v["loss"], v["best"], v["cell"]))
        def v(cell):
            return f'{cell["cell"]} 格 · {cell["hits"]}/{fold["nv"]}'
        g, o = pick(r), pick(r[:4])
        require(g["cell"] == selected["gin"][0]["cell"]
                and o["cell"] == selected["original"][0]["cell"], "V 选择")
        scores = [fmt(result["table"][m]["folds"][i], 3) for m in ("original", "gin", other)]
        gap = point(result["paired"][other]["accuracy"]["folds"][i], 3)
        size = " / ".join(str(fold[m]) for m in ("nt", "nv", "n"))
        nums = [str(i), size, v(o), v(pick(r[4:])), str(g["cell"]), *scores, gap]
        lines.append("| "+" | ".join(nums)+" |")
    return lines


def report(a, doc, fit, train, blocks):
    out = preamble(a)
    for k in KEYS:
        out.extend(rank_lines(k, doc))
        out.extend(paired_gin(k, fit, doc, blocks[k]))
        out.extend(diagnostics(k, fit, doc, train))
    out.extend(["", "共核对 "+str(train["fits"])+" 次拟合。"
                "前四格作参照的额外复训来自 "+str(train["modern_gin_folds"])+" 折。"
                "全部入选模型、逐轮正确数、验证损失和按规则复算的选轮见上方记录。"
                "这些数值只说明本次登记范围，不代表所有模型的性能上限。"])
    n = None
    for line in out:
        if line.startswith("|"):
            count = line.count("|")
            if n is not None:
                require(n == count, "表格列数")
            n = count
        else:
            n = None
    return "\n".join(out)+"\n"


def write(path, text):
    with path.open("x", encoding="utf-8", newline="\n") as fp:
        fp.write(text)
    sha = sha256(path.read_bytes()).hexdigest()
    print(path.name, sha, flush=True)
    return sha


def load(folder, demo):
    train = data_file(folder/"check-fitted.json")
    verified = data_file(folder/"check-scored.json")
    require(train["verified"] and verified["verified"] and
            train["synthetic"] is demo and verified["synthetic"] is demo and
            train["checker"] == verified["checker"] ==
            sha256((HERE/"author_verify_b.py").read_bytes()).hexdigest() and
            train["fitted"] == verified["fitted"], "检查来源")
    fit = data_file(folder/"fitted.json", train["fitted"])
    score = data_file(folder/"scored.json", verified["scored"])
    verified_again = verify_reports(folder, verified["fitted"], verified["predicted"],
                                     verified["scored"], tiny=demo)
    require(all(verified[k] == v for k, v in verified_again.items()), "配对复算不符")
    blocks = {k: data_file(folder/("trials-"+k+".json"), train["trials"][k]) for k in KEYS}
    from author_verify_b import check_training
    observed = check_training(fit, data_file(folder/"partition.json"), blocks, tiny=demo)
    require(all(train[k] == v for k, v in observed.items()), "拟合复算不符")
    if demo:
        import author_check_summary
        from author_summary import summarize
        mock = author_check_summary.made_up()
        a = dict(results=summarize(mock))
        verify_replication(mock, a["results"])
    else:
        q = data_file(folder/"check-replication.json")
        require(q["verified"] and q["checker"] == sha256((HERE/"author_verify_a.py").read_bytes()).hexdigest(),
                "A 复算器")
        a = data_file(folder/"replication.json", q["replication"])
        counts = data_file(folder/"replication-counts.json", q["counts"])
        require(verify_replication(counts["data"], a["results"]) == q["checked"]
                and a["counts"] == q["counts"], "复现复算不符")
    return a, score, fit, train, blocks


if __name__ == "__main__":
    from authorgin import gate
    from author_verify_b import location
    require(len(sys.argv) in (1, 2) and sys.platform == "linux" and
            os.environ["CUDA_VISIBLE_DEVICES"] == "", "服务器 CPU")
    version = gate.bound()
    target = location("")/"reports"
    demo = len(sys.argv) == 2
    if demo:
        directory = location(sys.argv[1])/"reports"
        prefix = "layout-test-"+version[:10]+"-"
    else:
        directory = HERE.parent/"results/gin-author"
        prefix = "final-"+version[:10]+"-"
    inputs = load(directory, demo)
    figure = chart(inputs[0], inputs[1], demo)
    tables = report(*inputs)
    require(len(figure.encode("utf8")) < 900000, "图表大小")
    write(target/(prefix+"ranking.html"), figure)
    if demo:
        tables = tables.replace("# 05c", "# 人造数据，仅验证排版 · 05c", 1)
    write(target/(prefix+"tables.md"), tables)
    print("layout verified", version)
