"""04h · 对已封存的 25 份逐通道矩复算主指标、反例和描述判定。"""
import argparse
import json
import math
import re
from pathlib import Path
from statistics import mean

import numpy as np
from collect_gin_noise import reproduce
from direct_export import read
from gin_noise import EPS, SITES, VIEWS, Q, require
from gin_noise_sources import ARMS, NODES, REPORT, SEEDS, F, G, evidence, lf

LABEL = dict(a="A", anorm="A′", scale="scale", s="S", snorm="S′")
PLACES = dict(norm1="卷积", norm2="前馈")
MODES = dict(step="逐步", mean="时间平均")
PAIRS = (("a", "anorm"), ("a", "scale"), ("a", "snorm"), ("scale", "anorm"),
         ("snorm", "s"), ("anorm", "snorm"))
GROUPS = tuple(str(i) for i in range(5))


def pooled(rows, key):
    values = [row[key] for row in rows]
    return None if None in values else mean(values)


def check_bn(row, arm):
    names = {"norm1", "norm2"}
    if arm in ("anorm", "snorm"):
        names.update(("act.0.before", "ff.1.before"))
    require(row.keys() == names, "BN 摘要不全")
    for layer in row.values():
        require(layer.keys() == {"gamma", "delta"}, "BN 项目不全")
        for z in layer.values():
            require(z.keys() == {"mean", "mean_abs", "p10", "p50", "p90"}
                    and all(math.isfinite(t) for t in z.values())
                    and z["p10"] <= z["p50"] <= z["p90"]
                    and z["mean_abs"] + 1e-12 >= abs(z["mean"]), "BN 统计无效")


def channels(raw, expected, site):
    names = {"mx", "my", "x2", "y2", "vx", "vy", "cov2", "total", "inner"}
    require(raw.keys() == names | {"n"} and raw["n"] == expected, "观测项或范围不符")
    x = {k: np.asarray(raw[k], dtype=np.float64) for k in names}
    for k, t in x.items():
        require(t.shape == (60,) and np.isfinite(t).all(), "通道数或非有限值")
        if k not in ("mx", "my", "cov2"):
            require((t >= 0).all(), "负方差或二阶矩")
    vx, vy, total = x["vx"], x["vy"], x["total"]
    denom = vx + vy
    tol = 1e-12 + 1e-9*denom
    require(np.all(np.abs(total - (denom + x["cov2"])) <= tol)
            and np.all(np.abs(x["cov2"]) <= 2*np.sqrt(vx*vy) + 1e-10 + 1e-11*denom), "协方差不符")
    for a in ("x", "y"):
        require(np.allclose(x[a+"2"], x["v"+a]+x["m"+a]**2, rtol=1e-9, atol=1e-12),
                "均值和二阶矩不符")
    if site == "norm1":
        require(not x["inner"].any(), "首处不应有内部屏蔽")
    outside = Q*x["y2"]
    noise = outside + x["inner"]
    valid = denom > 0
    result = dict(
        share=float(np.mean(noise/(noise+total+EPS))),
        unbounded=float(np.mean(noise/(total+EPS))),
        zero_total=int((total == 0).sum()),
        zero_both=int((total+noise == 0).sum()),
        fraction=float(np.mean(vy[valid]/denom[valid])) if valid.any() else None,
        sum_fraction=float(vy.sum()/denom.sum()) if valid.any() else None,
        zero_fraction=int((~valid).sum()),
        rms_x=math.sqrt(x["x2"].mean()), rms_y=math.sqrt(x["y2"].mean()),
        var_x=float(vx.mean()), var_y=float(vy.mean()), cov2=float(x["cov2"].mean()),
        variance=float(total.mean()), n_outer=float(outside.mean()), n_inner=float(x["inner"].mean()),
        n_all=float(noise.mean()), outer_share=float(np.mean(outside/(outside+total+EPS))))
    return result


def block_summary(row, steps, n=NODES):
    require(row.keys() == set(VIEWS), "必须同时有逐步和时间平均统计")
    if not steps:
        require(row["step"] == row["mean"], "普通版时间统计不一致")
    for k in ("mx", "my"):
        require(np.allclose(row["mean"][k], row["step"][k], rtol=1e-9, atol=1e-11),
                "时间平均的一阶矩不符")
    for k in ("vx", "vy", "total", "inner"):
        require(np.all(np.array(row["mean"][k]) <= np.array(row["step"][k])+1e-9),
                "时间分解错误")
    return {"step": n*(steps or 1), "mean": n}


def summarize(blocks, arm, steps, n=NODES):
    require(blocks.keys() == set(GROUPS), "缺少残差块")
    summary = {s: {v: [] for v in VIEWS} for s in SITES}
    for i in GROUPS:
        b = blocks[i]
        require(b.keys() == set(SITES) | {"bn"}, "残差位置不符")
        check_bn(b["bn"], arm)
        for site in SITES:
            sizes = block_summary(b[site], steps, n)
            for view in VIEWS:
                summary[site][view].append(channels(b[site][view], sizes[view], site))
    for site in SITES:
        by_view = summary[site]
        for step, avg in zip(by_view["step"], by_view["mean"], strict=True):
            between = avg["var_y"]
            step["node_var_y"] = between
            step["time_var_y"] = max(0., step["var_y"] - between)
    return summary


def contrast(data, site, left, right, field):
    result = {}
    for view in VIEWS:
        diffs = []
        for seed in SEEDS:
            a, b = (data[v, seed][site][view] for v in (left, right))
            diffs.append([None if x[field] is None or y[field] is None else x[field]-y[field]
                          for x, y in zip(a, b, strict=True)])
        per_seed = [mean(row) if None not in row else None for row in diffs]
        full = None not in per_seed
        result[view] = dict(diff=mean(per_seed) if full else None, paired=per_seed,
                            positive=sum(x > 0 for x in per_seed) if full else None,
                            negative=sum(x < 0 for x in per_seed) if full else None,
                            blocks=diffs)
    return result


def every(pair, direction):
    return all(pair[v][direction] == len(SEEDS) for v in VIEWS)


def decide(data):
    by_site = {}
    for site in SITES:
        pairs = {a+"-"+b: contrast(data, site, a, b, "share") for a, b in PAIRS}
        common = {v: all(pairs["a-"+b][v]["positive"] == 5 for b in ("anorm","scale","snorm"))
                  for v in VIEWS}
        by_site[site] = dict(pairs=pairs, common_by_view=common, common=all(common.values()),
                             conflict=len(set(common.values())) > 1,
                             counterexample=every(pairs["scale-anorm"], "positive"))
    fraction = contrast(data, "norm1", "snorm", "s", "fraction")
    count = sum(x["common"] for x in by_site.values())
    conflict = any(s["conflict"] for s in by_site.values())
    return dict(sites=by_site, first_fraction=fraction, decline=every(fraction, "negative"),
                common_sites=count, widespread=count == 2, close_common=count == 0 and not conflict)

def compute(root=REPORT, approved=Path("tasks/04h-reviewed.json")):
    directory = root/"records"
    anchor = read(root/"receipt.json")
    commit = anchor["commit"]
    require(commit == read(approved)["commit"] and re.fullmatch("[0-9a-f]{40}", commit)
            and lf(directory/"seal.json") == anchor["seal"],
            "运行提交或封存指纹不符")
    seal = read(directory/"seal.json")
    reference = evidence()
    keys = reference["sources"]
    files = {k+".json" for k in keys} | {"registration.json"}
    require(seal["files"].keys() == files and seal["commit"] == commit
            and {p.name for p in directory.iterdir()} == files | {"seal.json"}, "清单不符")
    for p, digest in seal["files"].items():
        require(lf(directory/p) == digest, "封存文件变化 " + p)
    reg = read(directory/"registration.json")
    require(all(reg[k] == v for k, v in reference.items()) and reg["commit"] == commit
            and (reg["nodes"], reg["batches"], reg["threads"], reg["device"]) == (NODES,32,1,"cpu")
            and re.fullmatch("[a-f0-9]{64}", reg["order"])
            and 0 < reg["start_ns"] < seal["done_ns"], "登记或执行环境不符")
    data, entries, errors = {}, {}, []
    for key, src in keys.items():
        row = read(directory/(key+".json"))
        require(row["key"] == key and row["source"] == src and row["commit"] == commit
                and row["order"] == reg["order"], "来源、顺序或编号不符")
        arm, seed = src["arm"], src["seed"]
        directory_old = G if arm.endswith("norm") else F
        old = read(directory_old/"probes"/(key+".json"))
        err = reproduce(row["previous"], old["activities"])
        require(row["errors"] == err, "复现记录被改写")
        errors.append(err)
        item = summarize(row["blocks"], arm, src["steps"])
        data[arm, seed] = entries[key] = item
    require(set(data) == {(a, s) for a in ARMS for s in SEEDS}, "配对不全")
    groups = {}
    for arm in ARMS:
        groups[arm] = {}
        for site in SITES:
            groups[arm][site] = {}
            for v in VIEWS:
                rows = [b for seed in SEEDS for b in data[arm,seed][site][v]]
                groups[arm][site][v] = {
                    k: (sum(r[k] for r in rows) if k.startswith("zero_") else pooled(rows,k))
                    for k in rows[0]}
    seconds = (seal["done_ns"]-reg["start_ns"])/1e9
    return dict(commit=commit, seal=anchor["seal"], models=len(data),
                seconds=seconds, review_time=seconds > 3600,
                reproduction={k:max(e[k] for e in errors) for k in errors[0]},
                groups=groups, tests=decide(data), records=entries)


def fmt(value, scale=1., signed=False):
    if value is None:
        return "未定"
    return format(value*scale, "+.4f" if signed else ".4f").replace("-", "−")


def mark(site):
    if site["conflict"]:
        return "口径冲突，未定"
    return "存在共同差异" if site["common"] else "未满足"


def table(rows, headers):
    return ["| " + " | ".join(headers) + " |",
            "| --- |" + " ---: |" * (len(headers)-1),
            *["| " + " | ".join(map(str, r)) + " |" for r in rows], ""]


def render(result):
    t = result["tests"]
    g = result["groups"]
    report = ["# 04h · GIN+ 两次相加前的局部 dropout 扰动", "",
              "[事前规则](../../tasks/04h-codex-gin-noise.md) | [逐项复算](summary.json) | "
              "[封存清单](records/seal.json) | [来源](records/registration.json)", "",
              "A 和 S 是原普通、原脉冲 GIN+。A′ 和 S′ 增加 16 处归一化。scale 为普通版各激活除以 2。"
              "以下是前 512 张训练图的局部条件方差。未增加任何训练、验证或测试。",
              "", "## 主指标", "",
              "每通道先算 N/(N+V+0.00001)，再按通道、块、种子等权平均。表中为百分数。"
              "N 是在原特征上施加该分支的屏蔽时预期增加的方差，V 是无屏蔽时两路之和的方差。"
              "前馈列同时计内外两层屏蔽。该数不能换算成实际训练的丢弃概率。", ""]
    report += table([[LABEL[a]] + [fmt(g[a][s][v]["share"],100)+"%" for s in SITES for v in VIEWS]
                     for a in ARMS], ["设置"]+[PLACES[s]+" · "+MODES[v] for s in SITES for v in VIEWS])
    for s, site in t["sites"].items():
        report += ["### "+PLACES[s]+"分支", "", mark(site)+"。"
                   + ("scale 两种口径均 5 对高于 A′，验证均值未提高，不支持简单单调剂量关系。"
                      if site["counterexample"] else "未触发 scale 的反例条件。仍不能证明剂量关系。"),
                   "", "下表为左减右的占比差（百分点）。各单元同时列均值差和 5 个种子中严格为正的次数。"
                   "各块正对数按 1 至 5 块排列，来自同一批种子。", ""]
        rows = []
        for a,b in PAIRS:
            pair = site["pairs"][a+"-"+b]
            cells = [LABEL[a]+" − "+LABEL[b]]
            for view in VIEWS:
                item = pair[view]
                pos = [sum(z > 0 for z in block) for block in zip(*item["blocks"], strict=True)]
                cells.extend([fmt(item["diff"],100,True)+f"（{item['positive']}/5）",
                              "、".join(map(str,pos))])
            rows.append(cells)
        report += table(rows, ["对照", "逐步", "各块正对数", "时间平均", "各块正对数"])
    report += ["## 去均值份额和方差分解", "",
               "首次相加处 S′ 减 S 的分支份额变化（百分点）如下。分母为零记空，"
               "不完整的五块均值不参与方向判断。", ""]
    report += table([[MODES[v],fmt(x["diff"],100,True),
                      "未定" if x["negative"] is None else str(x["negative"])+"/5"]
                     for v,x in t["first_fraction"].items()],["口径","份额差","严格为负"])
    report += ["两种口径均下降，配合已知验证上升，不支持改善只靠放大卷积分支。"
               if t["decline"] else "未满足两种口径均下降的条件。不能据此判断放大有效。", "",
               "份额为 Var(y)/(Var(x)+Var(y))。先算各通道后均值，另给各块求和相除后的均值。"
               "节点间与时间内两项相加得到逐步 Var(y)。后两列是卷积或前馈分支外层屏蔽与内层贡献。", ""]
    report += table([[LABEL[a]+" · "+PLACES[s],fmt(r["fraction"],100),fmt(r["sum_fraction"],100),
                      fmt(r["var_x"]),fmt(r["node_var_y"]),fmt(r["time_var_y"]),fmt(r["cov2"]),
                      fmt(r["n_outer"]),fmt(r["n_inner"])]
                     for s in SITES for a in ARMS for r in [g[a][s]["step"]]],
                    ["逐步","份额 %","求和比 %","Var(x)","节点间","时间内","2Cov","外层","内层贡献"])
    report += ["## 补充量及分母检查", "",
               "无界比为 N/(V+0.00001)。后三列分别为 ε 置零时无界比、有界比和分支份额的零分母通道总数。"
               "每行 5 个种子 × 5 个块 × 60 通道。各层 BN 摘要与全部通道矩在[原始记录](records/)。", ""]
    report += table([[LABEL[a]+" · "+PLACES[s]+" · "+MODES[v],fmt(r["unbounded"]),
                      fmt(r["rms_x"]),fmt(r["rms_y"]),r["zero_total"],r["zero_both"],r["zero_fraction"]]
                     for s in SITES for a in ARMS for v in VIEWS for r in [g[a][s][v]]],
                    ["位置及口径","无界比","RMS(x)","RMS(y)","无界零","有界零","份额零"])
    worst = result["reproduction"]
    no_support = ("两处都未满足，关闭这条共同解释。" if t["close_common"]
                  else "存在口径冲突，整体未定，不关闭共同解释。")
    report += ["## 边界和复现", "",
               [no_support,"仅一处满足，未得出两处共同差异。",
                "两处均有广泛共同差异，只支持条件存在。"][t["common_sites"]]
               +"这不能识别训练时上游屏蔽、批统计、后续阈值响应或验证分的因果来源。"
               "不重启捷径比例训练，也不改变历史判定。", "",
               f"运行提交 `{result['commit']}`。25 份旧模型各 32 批，CPU 单线程，"
               f"用时 {result['seconds']:.2f} 秒。21 层激活、5 块残差复现的最大均值或 RMS 绝对误差"
               f"为 {worst['absolute']:.6g}，最大误差与预设容差之比为 {worst['relative_to_limit']:.6g}，"
               f"最大零值或饱和比例差为 {worst['rate']:.6g}，直方图最大总变差为 {worst['tv']:.6g}。", "",
               "在仓库根目录执行 `python scripts/report_gin_noise.py --check` 可离线复算，"
               "无需访问模型或训练图。"]
    if result["review_time"]:
        report.insert(2, "**单线程超过 3,600 秒预算目标，须复核。**\n")
    return "\n".join(report)+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    options = parser.parse_args()
    value = compute()
    outputs = {"summary.json": json.dumps(value, sort_keys=True, allow_nan=False, indent=2)+"\n",
               "summary.md": render(value)}
    for name, data in outputs.items():
        path = REPORT/name
        if options.check:
            require(path.read_text(encoding="utf8") == data, name+" 复算不符")
        else:
            with path.open("x", encoding="utf8", newline="\n") as stream:
                stream.write(data)
    print("封存和 25 份记录复算通过")
