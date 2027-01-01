"""04o 从已封存的结果生成可追溯表格，表中单位和分母固定。"""
import hashlib
import json
from pathlib import Path

from direct_export import read
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash
from readout_recount import recount
from readout_results import REPORT, archived

APPROVAL = Path("tasks/04o-evaluation-reviewed.json")
INDEX = ("[结论](summary.md) · [主检和对照](tables.md) · [筛选](screen.md) · "
         "[探针](probes.md) · [逐份结果](runs.md) · [复算](REPRODUCE.md) · [完整统计](summary.json)")
TEAMS = ["Codex", "Claude Opus 5.6", "Gemini 4 Neon"]
PHASES = ("profile", "train", "ptrial", "probe", "htrial", "joint", "capture", "score")
ORDER = "IO0 IL0 ID0 IH0 RO0 RL0 ZO0 ZL0 IL* RO* RL* ZO* ZL*".split()
PROBES = "m0 branches sum separate B T P".split()


def as_json(obj):
    return json.dumps(obj, sort_keys=True, indent=2, ensure_ascii=False, allow_nan=False)+"\n"


def iv(z):
    return f"[{z[0]:+.3f}, {z[1]:+.3f}]"


def expr(labels):
    return "`"+(" − ".join(labels[:2])+(" − "+labels[2]+" + "+labels[3] if len(labels) == 4 else ""))+"`"


def win(rec):
    d = rec["paired_delta"]
    return f"{sum(v>0 for v in d)}/{d.count(0)}/{sum(v<0 for v in d)}"


def yes(value):
    return "是" if value else "否"


def wd(i):
    return {0: "0", 1: "0.0001", 3: "0.0003"}[i]


def label(t):
    return f"`{t}`"


def fmt(q):
    return f"{q['mean']:.4f}"


def finish(rows):
    return "\n".join(rows).rstrip()+"\n"


def screen_table(result):
    rows = ["# CIFAR10-SP 各配方的两次筛选", "", INDEX, "",
            "每行用编号 1101 和 1102。R 有 30,000 张图，V 有 5,000 张。按两次 V 正确数之和"
            "最大选入确认，平分先选低 dropout，再选低 L2。边界按本组网格确定，0 也计入。"
            "筛选模型均没有在 W 上评分。", ""]
    for name in ("IL", "ZO", "ZL", "RO", "RL"):
        group = result["screen"][name]
        p, d = group["selected"]
        rows += [f"## {name}", "",
                 f"入选配置为 dropout {p}%、L2 {wd(d)}。dropout 在边界为"
                 f"{yes(group['percent_boundary'])}，L2 在边界为{yes(group['l2_boundary'])}。", "",
                 "|dropout|L2|R 均值 %|V 正确数 1101|V 正确数 1102|V 均值 %|入选|",
                 "|---:|---:|---:|---:|---:|---:|---|"]
        for item in group["grid"]:
            a, b = item["v"]["count"]
            rows.append(f"|{item['percent']}%|{wd(item['l2_index'])}|{fmt(item['r'])}|{a}|{b}|"
                        f"{fmt(item['v'])}|{yes(item['win'])}|")
        rows.append("")
    return finish(rows)


def main_table(result):
    rows = ["# CIFAR10-SP 读出结构与同拍探针", "", INDEX, "",
            "R、V、W 分别有 30,000、5,000、5,000 张图。均值是各编号准确率的算术平均，"
            "标准差用编号数减一作分母。W 是本轮的内部留出。星号为只用 V 入选的配方，"
            "与零档重合时，同编号只训练和评估一次。", "",
            "I 为八步 IF，R 为普通 ReLU，Z 为静态九档。O 用原图级分类器，L 在平均后接线性层，"
            "D 在读出时扣除直达项，H 在平均后接两层隐藏 ReLU 的同宽头。"
            "T、B、P 是同一批 IO0 主体上的岭探针，详见[探针页](probes.md)。", "",
            "|组|编号数|dropout|L2|参数量|R %|V %|W %|W 标准差|W 前八号 %|相同配方|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for tag in ORDER+PROBES:
        item = result["groups"][tag]
        recipe = (f"{item['percent']}%|{wd(item['l2_index'])}|{item['parameters']:,}"
                  if tag in ORDER else "—|—|—")
        alias = item.get("alias")
        rows.append(f"|{label(tag)}|{len(item['seeds'])}|{recipe}|{fmt(item['r'])}|{fmt(item['v'])}|"
                    f"{fmt(item['w'])}|{item['w']['sd']:.3f}|{item['first8']['w']:.4f}|"
                    f"{label(alias) if alias else '—'}|")
    rows += ["", "## 三项主检", "",
             f"每个差值均用相同的 {result['n']} 个编号，单位为百分点。胜、平、负按编号计。"
             "每项双侧 α = 0.05/3，后两项均要求两行同时通过。每行要求点值至少 1 点、"
             "两个区间下界均大于零，反向对称。实用相当要求两个区间全在 (−1, 1) 内。"
             "疑似失训、保护前后判定不一致或同拍交换量不足时记未定。", "",
             "|主检|对照|均值差|胜/平/负|交叉重抽|Welch|原判|最终|",
             "|---|---|---:|---:|---:|---:|---|---|"]
    ids = {"readout": "一", "relu": "二", "synchrony": "三"}
    for q in result["tests"]:
        rows.append(f"|{ids[q['test']]}|{expr(q['labels'])}|{q['delta']:+.4f}|{win(q)}|"
                    f"{iv(q['crossed']['adjusted'])}|{iv(q['welch']['adjusted'])}|"
                    f"{q['raw']}|{q['verdict']}|")
    rows += ["", "。".join(f"主检{v}{'通过' if result['gates'][k]['passed'] else '未通过'}"
                              for k, v in ids.items())+"。", "",
             "### 每份正确数上下浮动一张图的保护", "",
             "交叉重抽在端点上外移，Welch 取标准差上界和自由度下界。"
             "这不覆盖在每次重抽中任意改变出错图的位置。", "",
             "|对照|点值范围|交叉重抽外界|Welch 外界|疑似失训|交换不足|保护判定|",
             "|---|---:|---:|---:|---|---|---|"]
    for q in result["tests"]:
        a = q["sensitivity"]
        block = yes(q["exchange_failed"]) if q["test"] == "synchrony" else "—"
        flags = "、".join(map(label, a["impaired"])) or "无"
        rows.append(f"|{expr(q['labels'])}|{iv(a['points'])}|{iv(a['crossed'])}|"
                    f"{iv(a['welch'])}|{flags}|{block}|{a['verdict']}|")
    rows += ["", "## 其余预定对照", "",
             "统一只取编号 1111–1118。以下为名义 95% 区间，仅供描述。"
             "四项的顺序为第一项减第二项，再减第三项、加第四项。相同配方不重复抽样。", "",
             "|对照|均值差|胜/平/负|交叉重抽|Welch|重抽次数|",
             "|---|---:|---:|---:|---:|---:|"]
    for q in result["descriptive"]:
        rows.append(f"|{expr(q['labels'])}|{q['delta']:+.4f}|{win(q)}|"
                    f"{iv(q['crossed']['nominal'])}|{iv(q['welch']['nominal'])}|{q['draws']:,}|")
    rows += ["", "## 失训检查", "",
             "绝对条件看全组 R 是否不超过 20%。相对条件看共同编号，参照减目标的 R 差至少 5 点，"
             "且 V 或 W 差至少 1 点。别名另继承固定组的标记。主检三也检查主体 IO0。", "",
             "|目标|参照|绝对 / 配对编号数|R 全组 %|R 前八号 %|R 差|V 差|W 差|原始 / 保护|",
             "|---|---|---:|---:|---:|---:|---:|---:|---|"]
    for tag in ORDER+["B", "T", "P"]:
        flag = result["flags"][tag]
        item = result["groups"][tag]
        d, n = flag["drop"], flag["n"]
        rows.append(f"|{label(tag)}|{label(flag['ref'])}|{flag['absolute_n']} / {n}|"
                    f"{fmt(item['r'])}|{item['first8']['r']:.4f}|{d['r']/(300*n):+.4f}|"
                    f"{d['v']/(50*n):+.4f}|{d['w']/(50*n):+.4f}|{yes(flag['flags'])} / "
                    f"{yes(result['sensitive'][tag]['flags'])}|")
    return finish(rows)


def pct(q):
    return "无分母" if q is None else f"{q*100:.3f}%"


def probes_table(result):
    rows = ["# 冻结主体的读出诊断", "", INDEX, "",
            "## 原始主体在 R 与 V 上的诊断", "",
            "A 为旧八步 IF，P 为旧 20% dropout 普通 GCN，C 为旧零正则普通 GCN。"
            "各取 1011–1018 八个编号，旧主体训练时见过 W，所有旧模型只用于 R 和 V。"
            "原头在旧实验已用 V 选轮。重拟合用固定 40 轮末轮，普通主体的两种重拟合相同，只做一次。"
            "下列结果只反映这些条件下的可读性。", "",
            "m0 为直接输入的节点均值，branches 为四个残差分支均值之和，"
            "sum 为两者相加，separate 为五项拼接。岭探针按 R 内部 27,000 张拟合、3,000 张选 λ，"
            "平局取较大 λ，再在全 R 上拟合。主体已见过 R，内部选择可能偏好较弱的惩罚。"
            "边界次数按最小值 0.0001 和最大值 10 分列。", "",
            "|主体|读出|R %|V %|V 标准差|岭特征数|重拟合参数量|λ 下 / 上边界次数|",
            "|---|---|---:|---:|---:|---:|---:|---:|"]
    for tag in ("A", "P", "C"):
        old = result["old"][tag]
        parts = [("原分类器", old["original"])]
        parts.extend((name, old["ridge"][name]) for name in PROBES[:4])
        parts.extend((name, old["refit"][key]) for name, key in
                     (("重置原头", "original"), ("先平均再用 ReLU", "continuous")) if key in old["refit"])
        for title, group in parts:
            penalty = group.get("penalty")
            vs = f"{penalty['low']} / {penalty['high']}" if penalty else "—"
            rows.append(f"|{tag}|{title}|{fmt(group['r'])}|{fmt(group['v'])}|{group['v']['sd']:.3f}|"
                        f"{penalty['features'] if penalty else '—'}|{group.get('parameters', '—')}|{vs}|")
    rows += ["", "## 固定直达项的改判", "",
             "旧主体在 sum 岭探针上固定直达项，新 IL 在它自己的线性头上固定。"
             "只用 R 的均值替换直接贡献，输入经过各分支的间接作用仍保留。"
             "向对、向错和总改判均占全段，含从一种错判换成另一种的情况。", "",
             "|组|分段|编号数|原来 %|固定后 %|变化点数|向对 %|向错 %|总改判 %|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for tag in ("A", "P", "C", "IL0", "IL*"):
        historic = tag in result["old"]
        base = (result["old"] if historic else result["groups"])[tag]
        for key in ("v" if historic else "vw"):
            rec = base["fixed_"+key]
            r = rec["mean"]
            rows.append(f"|{label(tag)}|{key.upper()}|{len(rec['before'])}|{r['before']:.4f}|"
                        f"{r['after']:.4f}|{rec['after_minus_before']:+.4f}|{r['gain']:.4f}|"
                        f"{r['loss']:.4f}|{r['changed']:.4f}|")
    rows += ["", "## 新 IO0 主体的岭探针", "",
             "B 把五个均值和第 2–4 层七组静态边特征拼接。T 在 B 上增加实际同拍残差，"
             "P 增加同维的置乱残差。置乱只改变额外特征，网络输出始终来自同一遍前向。"
             "每份拟合的 λ 和六个候选的正确数见[逐份记录](runs.md)。", "",
             "|读出|特征数|有效列范围|R %|V %|W %|W 标准差|λ 下 / 上边界次数|",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name in PROBES:
        item = result["groups"][name]
        p = item["penalty"]
        rows.append(f"|{name}|{p['features']}|{min(p['used'])}–{max(p['used'])}|{fmt(item['r'])}|"
                    f"{fmt(item['v'])}|{fmt(item['w'])}|{item['w']['sd']:.3f}|{p['low']} / {p['high']}|")
    act = result["exchange"]
    rows += ["", "## W 上的交换幅度", "",
             "活跃边通道组合要求边的两端不同且各自发放 1–7 次。主条件只限制计数相同，"
             "另两种还限制入度档或末态电位档。均方根为各编号真实减条件期望的残差均方根的均值。"
             "全边比例用总数相除，中位数在分母非零的编号上计算。", "",
             f"第二至第四层是否全部通过交换门槛为**{yes(act['identified'])}**。"
             "各层都要求每号分母非零且主条件的改变比例中位数至少为 20%。第一层只作诊断。", "",
             "|层|条件|活跃 / 全边|改变 / 全边|改变 / 活跃中位数|均方根|主条件过线|",
             "|---:|---|---:|---:|---:|---:|---|"]
    for layer in act["layers"]:
        for key, name in (("count", "计数"), ("degree", "再限入度"), ("voltage", "再限末态")):
            v = layer["changes"][key]
            gate = yes(layer["threshold_met"]) if key == "count" and layer["layer"] > 1 else "—"
            rows.append(f"|{layer['layer']}|{name}|{pct(layer['active_weighted'])}|{pct(v['all_weighted'])}|"
                        f"{pct(v['median'])}|{v['rms_mean']:.7f}|{gate}|")
    rows += ["", "### 各编号及各层的边通道组合", "",
             "表中各项均为有向边与通道的组合数。全部、活跃及各条件改变的组合数均按图累加。", "",
             "|编号|层|全部|活跃|活跃比例|计数改变|改变 / 活跃|改变 / 全部|再限入度改变|再限末态改变|",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for i, seed in enumerate(result["groups"]["IO0"]["seeds"]):
        for layer in act["layers"]:
            change = layer["changes"]
            main = change["count"]
            rows.append(f"|{seed}|{layer['layer']}|{layer['total'][i]}|{layer['active'][i]}|"
                        f"{pct(layer['active_fraction'][i])}|{main['changed'][i]}|"
                        f"{pct(main['fraction'][i])}|{pct(main['all_fraction'][i])}|"
                        f"{change['degree']['changed'][i]}|{change['voltage']['changed'][i]}|")
    return finish(rows)


def runs_table(result):
    rows = ["# 确认与探针逐份结果", "", INDEX, "",
            "## 从头训练的确认模型", "",
            "按逻辑配方逐份列出。共享模型只列一行。正确数分母依次为 R 的 30,000、V 的 5,000、"
            "W 的 5,000。每行可打开训练轨迹、同卡重载和封存结果。", "",
            "|组|编号|最佳轮|总轮数|R 正确数|V 正确数|W 正确数|W %|记录|",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    seen = set()
    for tag in ORDER:
        data = result["groups"][tag]
        for i, name in enumerate(result["aliases"][tag]):
            if name in seen:
                continue
            seen.add(name)
            shared = "、".join(label(k) for k in ORDER if name in result["aliases"][k])
            r, v, w = (data[k]["count"][i] for k in "rvw")
            rows.append(f"|{shared}|{data['seeds'][i]}|{data['best'][i]}|{data['epochs'][i]}|{r}|{v}|{w}|"
                        f"{w/50:.2f}|[训练](records/fit/training/{name}.json) · "
                        f"[重载](records/fit/reload/{name}.json) · "
                        f"[评分](records/evaluation/scores/{name}.json)|")
    require(len(seen) == result["models"], "逐份记录数量不符")
    rows += ["", "## 岭拟合", "",
             "内部选择正确数依次对应 λ 为 0.0001、0.001、0.01、0.1、1、10，分母均为 3,000。"
             "旧主体不评 W。编号链接到 R 和 V 上的详细拟合记录。", "",
             "|主体|编号|读出|内部选择正确数|入选 λ|有效列|R 正确数|V 正确数|W 正确数|",
             "|---|---:|---|---|---:|---:|---:|---:|---:|"]
    for arm in ("A", "P", "C", "IO0"):
        old = arm != "IO0"
        table = result["old"][arm]["ridge"] if old else result["groups"]
        seeds = result["old"][arm]["seeds"] if old else table[arm]["seeds"]
        for i, seed in enumerate(seeds):
            ref = f"response-gcn-{arm}-s{seed}" if old else result["aliases"][arm][i]
            for k in (PROBES[:4] if old else PROBES):
                row = table[k]
                p = row["penalty"]
                middle = " / ".join(map(str, p["inner_correct"][i]))
                held = "—" if old else row["w"]["count"][i]
                rows.append(f"|{arm}|[{seed}](records/probes/reports/{ref}.json)|{k}|{middle}|"
                            f"{p['selected'][i]:g}|{p['used'][i]}|{row['r']['count'][i]}|"
                            f"{row['v']['count'][i]}|{held}|")
    return finish(rows)


def output(result, checked):
    require(checked["seal"] == result["seal"] and checked["models"] == result["models"],
            "统计复核对象不符")
    return {"summary.json": as_json(result), "verified.json": as_json(checked),
            "tables.md": main_table(result), "screen.md": screen_table(result),
            "runs.md": runs_table(result), "probes.md": probes_table(result)}


def anchors(root):
    keys = ("fit/data.json", "fit/selected.json", "fit/frozen.json", "probes/ready.json",
            "probes/registration.json", "probes/frozen.json", "evaluation/joint.json",
            "fit/release.json", "evaluation/capture.json", "evaluation/seal.json")
    return {name: lf(root/name) for name in keys}


def validate_release(root, result, record, pressure):
    chosen = read(root/"fit/selected.json")
    p = read(root/"probes/frozen.json")
    source = read(root/"evaluation/joint.json")
    require(record["task"] == "04o" and record["plan"] == result["plan"]
            and record["anchors"] == anchors(root)
            and record["decisions"] == {k: TEAMS for k in PHASES if k not in ("profile", "train")}
            and record["checks"]["mode_before"] == record["checks"]["mode_after"] == "000"
            and record["checks"]["screen"] == chosen["count"] == 72
            and record["checks"]["confirm"] == result["models"] == source["count"]
            and record["checks"]["probes"] == p["count"]
            and record["checks"]["train_pressure"] == pressure["train"]["manifest_sha256"]
            and record["checks"]["probe_pressure"] == pressure["probe"]["manifest_sha256"]
            and record["checks"]["training_flags"] == lf(Path("tasks/04o-training-flags.md"))
            and pressure["train"]["frozen"] == record["anchors"]["fit/frozen.json"]
            and pressure["probe"]["frozen"] == record["anchors"]["probes/frozen.json"]
            and all(record[k] == source[k] == result[k] for k in ("train", "probe", "commit")),
            "分阶段复核、方向或执行回执不一致")


def check():
    root = REPORT/"records"
    receipt = read(REPORT/"receipt.json")
    result = archived()
    pressure = read(REPORT/"pressure.json")
    validate_release(root, result, read(APPROVAL), pressure)
    require(receipt["teacher"] is None and receipt["models"] == result["models"]
            and receipt["approval_sha256"] == lf(APPROVAL)
            and receipt["pressure_sha256"] == lf(REPORT/"pressure.json")
            and receipt["exits"] == {k: 0 for k in PHASES}
            and set(receipt["log_sha256"]) == set(PHASES)
            and all(receipt[k] == result[k] for k in ("train", "probe", "commit"))
            and receipt["inputs"] == result["inputs"]
            and receipt["anchors"] == anchors(root), "执行摘要不一致")
    checked = recount(root, result)
    generated = output(result, checked)
    require({k: hashlib.sha256(s.encode("utf8")).hexdigest() for k, s in generated.items()}
            == receipt["products"] == {k: lf(REPORT/k) for k in generated},
            "独立复算与归档表格不一致")
    require(content_hash(result) == receipt["summary"], "统计内容指纹变化")
    return checked


if __name__ == "__main__":
    print(as_json(check()), end="")
