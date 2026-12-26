"""从已封存的 JSON 离线复算 04f，既不加载模型也不访问数据。"""
import argparse
import json
import math
from pathlib import Path
import statistics

import numpy as np

from direct_export import read
from gin_mech_probe import unpack_bits
from gin_mech_run import metadata
from gin_mech_gate import FAILED, regular
from gin_mech_quarantine import inventory
from gin_mech_stats import PRIMARY, CUT, evaluate, analytic
from gin_mechanism import REPORT
from gin_study import CONFIRM, validation_count


LABELS = {
    "a": "原普通版", "s": "原八步脉冲版", "ad10": "普通版加 10% dropout",
    "sd10": "脉冲版加 10% dropout", "apost": "普通版残差后归一化",
    "spost": "脉冲版残差后归一化", "atemp": "普通版输出除 100",
    "stemp": "脉冲版输出除 100", "ainit": "普通版读出初值除 100",
    "ascale": "普通配方缩放", "acap": "普通配方缩放并截顶",
    "reverse": "普通配方八步 IF", "common": "脉冲配方普通 ReLU",
    "scale": "缩放", "clip": "缩放并截顶", "grid": "静态九档",
    "dead": "连续死区", "rate": "逐处回灌八步均值",
    "anodrop": "普通版去 dropout", "snodrop": "脉冲版去 dropout",
    "head": "仅分类头改回连续", "gate": "仅发送门改回连续",
    "twice": "仅发送脉冲幅度翻倍", "high": "全网阈值改成 4",
    "ad05": "普通版加 5% dropout", "ad20": "普通版加 20% dropout",
    "astrong": "普通版换强训练配方", "sstrong": "脉冲版换强训练配方",
}
FAMILY = {"gin": "GIN", "plus": "GIN+"}
HYP = {
    "drop": "GIN 加 10% dropout，普通版增益减脉冲版增益",
    "nodrop": "GIN+ 去 dropout，脉冲版增益减普通版增益",
    "post": "GIN 残差后归一化，普通版增益减脉冲版增益",
    "cap": "GIN 普通版缩放并截顶相对原普通版",
    "transmit": "GIN 原脉冲版相对逐处回灌均值",
    "head": "GIN+ 仅分类头改回连续相对原脉冲版",
}
VERDICT = {"recovery": "支持大幅追回", "contribution": "支持较大贡献",
           "below": "低于半差", "unclear": "未定", "quarantined": "核验未通过，无法判定"}


def across_blocks(name):
    return name.split(".", 2)[2] if name.startswith("blocks.") else name


def activity_table(items, group_name=across_blocks):
    sites = {}
    for key, (case, row, rec) in items.items():
        for name, data in rec["activities"]["layers"].items():
            group = group_name(name)
            target = sites.setdefault((case.family, case.variant, group), [])
            target.append(data)
    result = {fam: {} for fam in FAMILY}
    for (fam, variant, group), parts in sites.items():
        n = sum(p["n"] for p in parts)
        def pct(field):
            if all(p[field] is None for p in parts):
                return None
            return 100 * sum(p[field] for p in parts) / n
        summary = dict(n=n, silent=pct("silent"), saturated=pct("saturated"),
                       rms=math.sqrt(sum(p["n"]*p["rms"]**2 for p in parts)/n))
        if parts[0]["histogram"] is not None:
            hist = np.asarray([p["histogram"] for p in parts], dtype=np.int64).sum(axis=0)
            summary["histogram"] = hist.tolist()
            p = hist[hist > 0]/n
            summary["perplexity"] = float(np.exp(-np.dot(p, np.log(p))))
        result[fam].setdefault(variant, {})[group] = summary
    return result


def summarize(rows):
    measures = []
    for case, row, record in rows:
        h = row["history"]
        last = record["activities"]["blocks"][str(case.config().layers - 1)]
        metrics = dict(train=record["train"]["correct"]/450, val=validation_count(row["val_score"])/50,
                       first_val=record["val"]["correct"]/50,
                       tr_ce=record["train"]["ce"], va_ce=record["val"]["ce"],
                       confidence=100*record["val"]["confidence"], logit=record["val"]["logit_rms"],
                       val10=statistics.mean(t["val_score"] for t in h[-10:]),
                       ce1=h[0]["train_loss"], ce5=h[4]["train_loss"],
                       online=h[row["selected_epoch"]-1]["train_score"],
                       last_rms=last["output"], epoch=row["selected_epoch"])
        metrics["gap"] = metrics["train"]-metrics["val"]
        measures.append(metrics)
    stats = {k: statistics.mean(v[k] for v in measures) for k in measures[0]}
    return dict(n=len(rows), keys=[c.key for c, _, _ in rows],
                sd=statistics.stdev(v["val"] for v in measures), **stats)


RUN = "5b1bd46bd3f497c6e7081a92571782687949e506"
ARCHIVE = "259d48424e6644df9f82a8d9d074bbff97c65a2d"


def grouped_inputs(items):
    """每个模型保留训练整数、首次位图，以及首测和所有固定复测的逐图包络。"""
    rows, groups, hits, trains, official, bounds = ({f: {} for f in FAMILY} for _ in range(6))
    for key, (c, row, rec) in items.items():
        rows[c.family].setdefault(c.variant, []).append((c, row, rec))
    for f in FAMILY:
        for v, values in rows[f].items():
            values.sort(key=lambda x: x[0].seed)
            if tuple(c.seed for c, _, _ in values) != CONFIRM[f]:
                raise ValueError("训练编号配对失败")
            hits[f][v] = np.stack([unpack_bits(r["val"]["bits"]) for _, _, r in values])
            trains[f][v] = [r["train"]["correct"] for _, _, r in values]
            official[f][v] = [validation_count(row["val_score"]) for _, row, _ in values]
            low, high = [], []
            for _, _, probe in values:
                all_bits = [unpack_bits(probe["val"]["bits"])]
                if probe["replay"] is not None:
                    all_bits.extend(unpack_bits(t["bits"]) for t in probe["replay"]["passes"])
                low.append(np.min(all_bits, axis=0))
                high.append(np.max(all_bits, axis=0))
            bounds[f][v] = (np.stack(low), np.stack(high))
            groups[f][v] = summarize(values)
    return groups, hits, trains, official, bounds


def compute(root):
    sealed = read(regular(root / "seal.json"))
    meta = read(root / "registration.json")
    if meta["commit"] != RUN:
        raise ValueError("运行提交不符")
    if meta != metadata(meta["commit"], meta["budget"], meta["card"]):
        raise ValueError("登记不符")
    seal, items = inventory(root, meta)
    if (sealed != dict(seal, archive_commit=ARCHIVE) or set(seal["quarantine"]) != {FAILED} or
            inventory(root, meta, old_only=True)[0] != read(root / "anchors.json")):
        raise ValueError("封存后有改动")
    groups, hits, trains, official, bounds = grouped_inputs(items)
    for f in FAMILY:
        if abs(abs(groups[f]["a"]["val"]-groups[f]["s"]["val"])/2 - CUT[f]) > 1e-10:
            raise ValueError("基准差异与锁定值不一致")
    activities = activity_table(items)
    for block in (groups, activities):
        block["gin"]["spost"].update(status="quarantined", failed=[FAILED])
    tests = []
    for i, (key, f, weights, *_) in enumerate(PRIMARY, 1):
        if "spost" in weights:
            tests.append(dict(index=i, key=key, family=f, cut=CUT[f], weights=weights,
                              verdict="quarantined", initial_verdict="quarantined", failed=[FAILED]))
        else:
            tests.append(evaluate(i, hits[f], trains[f], official=official[f], envelope=bounds[f]))
    fresh = [r for c, r, _ in items.values() if not c.old]
    totals = dict(new=len(fresh), anchors=len(items)-len(fresh),
                  epochs=sum(r["epochs"] for r in fresh),
                  training_process_hours=sum(r["elapsed_seconds"] for r in fresh)/3600,
                  duration_hours=(max(r["end_ns"] for c, _, r in items.values() if not c.old) -
                                  min(w[1] for row in fresh for w in row["windows"]))/3.6e12)
    rechecks = {}
    for k, (case, row, rec) in items.items():
        if rec["replay"] is None:
            continue
        official_count = validation_count(row["val_score"])
        runs = rec["replay"]["passes"]
        lo, hi = bounds[case.family][case.variant]
        index = CONFIRM[case.family].index(case.seed)
        rechecks[k] = dict(delta=rec["val"]["correct"]-official_count,
                           replay=[s["correct"]-official_count for s in runs],
                           disputed=int((lo[index] != hi[index]).sum()))
    quarantine = {FAILED: rechecks.pop(FAILED)}
    return dict(commit=meta["commit"], totals=totals, excluded=meta["budget"]["excluded"],
                quarantine=quarantine, archive=ARCHIVE,
                rechecks=rechecks,
                groups=groups, tests=tests, activities=activities), items


def optimizer_interaction(groups, items):
    keys = {"s": 1, "common": -1, "reverse": -1, "a": 1}
    scores = {k: np.array([validation_count(items[j][1]["val_score"])/50
                           for j in groups["gin"][k]["keys"]]) for k in keys}
    s = scores["s"] - scores["common"]
    a = scores["reverse"] - scores["a"]
    diff = float((s-a).mean())
    welch, paired = analytic(diff, scores, keys)
    return dict(a=float(a.mean()), s=float(s.mean()), difference=diff,
                welch95=welch["nominal"], paired95=paired["nominal"])


def secondary(groups, items):
    """各侧全列。探索性差异仅报训练波动，不冒充另一次主检验。"""
    out = {}
    for family in FAMILY:
        base = groups[family]
        val = {k: np.asarray([validation_count(items[j][1]["val_score"])/50 for j in v["keys"]])
               for k, v in base.items()}
        pairs = []
        if family == "gin":
            pairs.extend([("ad10", "a"), ("sd10", "s"), ("apost", "a"), ("spost", "s"),
                          ("common", "a"), ("s", "common"), ("reverse", "a"),
                          ("s", "reverse"), ("ascale", "a"), ("acap", "ascale"),
                          ("scale", "common"), ("dead", "clip"), ("grid", "dead"),
                          ("atemp", "a"), ("stemp", "s"), ("ainit", "a"),
                          ("ad05", "a"), ("ad20", "a"), ("sstrong", "astrong"),
                          ("astrong", "a"), ("sstrong", "s")])
        else:
            pairs.extend([("anodrop", "a"), ("snodrop", "s"), ("head", "s"),
                          ("scale", "a"), ("twice", "s"), ("gate", "s"),
                          ("gate", "twice"), ("high", "s"), ("s", "rate")])
        pairs.extend([("clip", "scale"), ("grid", "clip"), ("rate", "grid"),
                      ("s", "grid"), ("grid", "a"), ("s", "a")])
        contrasts = []
        for left, right in pairs:
            if left not in val or right not in val:
                continue
            if "spost" in (left, right):
                contrasts.append(dict(left=left, right=right, verdict="quarantined", failed=[FAILED]))
                continue
            diff = val[left] - val[right]
            welch, paired = analytic(float(diff.mean()), val, {left: 1, right: -1})
            contrasts.append(dict(left=left, right=right, delta=float(diff.mean()),
                                  train=base[left]["train"]-base[right]["train"],
                                  wins=int((diff > 0).sum()), welch95=welch["nominal"],
                                  paired95=paired["nominal"]))
        out[family] = contrasts
    return out


def fmt(x):
    return f"{x:+.3f}"


def interval(pair):
    return f"[{fmt(pair[0])}, {fmt(pair[1])}]"


def markdown(result):
    totals = result["totals"]
    tests = result["tests"]
    usable = [item for item in tests if item["verdict"] != "quarantined"]
    groups = result["groups"]
    body = [
        "# 八步脉冲 GIN 的机制对照",
        "",
        f"只使用 CIFAR10-SP 的 45,000 张训练图和 5,000 张验证图。复核旧权重 {totals['anchors']} 份，"
        f"新增从头训练 {totals['new']} 次，共 {totals['epochs']:,} 轮。各组用首次最高验证分对应的权重。"
        "本页所有新准确率均非测试分数。[先前测试结果](../gin-verify/summary.md)原样保留。",
        "",
        "[研究解读](../../docs/GIN-MECHANISM.md) · [预先锁定的方案](../../tasks/04f-codex-gin-mechanism.md) · "
        "[全部单次记录](runs.md) · [统计原值](summary.json) · [原始登记](registration.json) · "
        "[封存清单](seal.json) · [生成脚本](../../scripts/report_gin_mechanism.py)",
        "",
        "**有一份核验未通过。** 第 3 项残差后归一化和涉及 spost 的比较无法判定。"
        "六个编号完整列示，其他五项仍按六项校正。见[隔离附则](../../tasks/04f-quarantine.md)。",
        "", "## 用同一份权重重新看训练图和验证图",
        "",
        "冻结归一化统计，关闭 dropout。训练分是选中权重一次看完全部训练图的结果，"
        "与训练途中边学边算的准确率分开。差距为训练减验证，单位为百分点。交叉熵按图平均。",
        "",
        "| 骨架 | 锚点 | 次数 | 训练 % | 验证 % | 差距 | 训练交叉熵 | 验证交叉熵 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for f in FAMILY:
        for v in ("a", "s"):
            g = groups[f][v]
            body.append(f"| {FAMILY[f]} | {LABELS[v]} | {g['n']} | {g['train']:.3f} | {g['val']:.3f} "
                        f"| {g['gap']:.3f} | {g['tr_ce']:.3f} | {g['va_ce']:.3f} |")
    body.extend([
        "", "## 六项主检验", "",
        "正值支持表中方向，单位为百分点。两列为六项 Bonferroni 校正后的双侧 99.167% 区间。"
        "“自身”指原落后方自身验证分的增量。GIN 看普通版，GIN+ 看脉冲版。"
        "两侧同时干预时，还要减去对手增量。第 5 项衡量传递时间变化的综合效应。",
        "",
        "| 干预 | 效应 | 自身 | 门槛 | Welch | 编号和图配对重抽 | 判定 |",
        "| --- | ---: | ---: | ---: | --- | --- | --- |",
    ])
    for r in tests:
        if r["verdict"] == "quarantined":
            body.append(f"| {r['index']}. {HYP[r['key']]} | 不计算 | 不计算 | {r['cut']:.3f} "
                        "| 不计算 | 不计算 | 核验未通过，无法判定 |")
            continue
        own = fmt(r["gain"]) if r["gain"] is not None else "不适用"
        body.append(f"| {r['index']}. {HYP[r['key']]} | {fmt(r['delta'])} | {own} "
                    f"| {r['cut']:.3f} | {interval(r['welch']['adjusted'])} "
                    f"| {interval(r['crossed']['adjusted'])} | {VERDICT[r['verdict']]} |")
    flags = [f"{r['index']} 的 {name}" for r in usable for name in r["flagged"]]
    body.extend([
        "", "大幅追回需要效应和自身增量均达到原验证差的一半，且两个校正区间下界都高于零。"
        "这并不要求区间下界达到半差。低于半差仅限所测剂量和配方，不能概括到整类方法。"
        "未定既不能证明有效，也不能证明等效。强档恢复分类头连续激活后属于混合模型。",
        "", ("按原口径，疑似失训或过度约束的主项为 " + "、".join(flags) + "。") if flags else "按原口径，可判定的主项未触发疑似失训标记。保护计算的标记另见下表。",
        "", "### 对配对和区间假设的敏感性", "",
        "第 3 项没有通过核验。以下区间、首测效应和数值敏感性均只计算其余五项。", "",
        "| 序号 | Welch 95% | 编号和图配对 95% | 仅编号配对 t 95% | 仅编号配对 t 校正 |",
        "| --- | --- | --- | --- | --- |",
    ])
    for r in usable:
        body.append(f"| {r['index']} | {interval(r['welch']['nominal'])} "
                    f"| {interval(r['crossed']['nominal'])} | {interval(r['paired']['nominal'])} "
                    f"| {interval(r['paired']['adjusted'])} |")
    body.extend(["", "### 训练登记与首次复测", "",
                 "单位为百分点。主点值用训练登记，按图重抽固定使用首次体检，不用复测替换。初判未加数值敏感性保护。",
                 "", "| 序号 | 原整数效应 | 首测效应 | 首测减原值 | 初判 | 最终 |",
                 "| --- | ---: | ---: | ---: | --- | --- |"])
    for r in usable:
        body.append(f"| {r['index']} | {fmt(r['delta'])} | {fmt(r['first_probe_delta'])} "
                    f"| {fmt(r['first_probe_delta']-r['delta'])} | {VERDICT[r['initial_verdict']]} "
                    f"| {VERDICT[r['verdict']]} |")
    body.extend(["", "### 复测与数值敏感性", "",
                 "主点值和按编号的区间都使用原训练记录，按图重抽固定使用首次体检。"
                 "[数值补遗](../../tasks/04f-numerics.md)要求两道单独的保护均不能改变判断。"
                 "其一在每个编号的原正确数上下各移动一张，另一项把复核中同一张图出现过的"
                 "最有利与最不利结果分别计入，重抽索引保持不变。两项不叠加。"
                 "下表效应及区间单位均为百分点。每项的最终判断见上表。",
                 "", "| 序号 | 保护 | 效应范围 | 自身下界 | 保守 Welch | 保守重抽 | 失训标记 | 判定 |",
                 "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |"])
    for r in usable:
        for name, row in r["sensitivity"].items():
            tag = {"envelope": "逐图", "uniform": "每次 ±1 张"}[name]
            own = fmt(row["gain"]) if row["gain"] is not None else "不适用"
            body.append(f"| {r['index']} | {tag} | {interval(row['range'])} | {own} "
                        f"| {interval(row['welch'])} | {interval(row['crossed'])} "
                        f"| {'、'.join(row['flagged']) or '无'} | {VERDICT[row['verdict']]} |")
    for key, data in result.get("quarantine", {}).items():
        body.extend(["", f"**未通过复核的单独记录** [{key}](replays/{key}.json) 首次偏差 {data['delta']:+d} 张，"
                     f"固定 10 次偏差依次为 {'、'.join(map(str, data['replay']))} 张。"
                     f"核验间对错发生变化的图数为 {data['disputed']}。无法恢复原训练逐图答案。"
                     f"见[一次性复核标记](begun/{key}.json)与[中断记录](../../tasks/04f-isolation.md)。"])
    body.extend(["", "以下只列首测与登记有差别且通过固定复测的模型，单位为张。偏差均相对原训练正确数。"
                 "异动图数统计首次和全部固定复测间发生过对错翻转的图。"
                 "仅第 11 个锚点另有[确定性复核](deterministic.json)，不参加统计。",
                 "", "| 模型 | 首次偏差 | 随后固定 10 遍的偏差 | 异动图数 |",
                 "| --- | ---: | --- | ---: |"])
    for key, data in result["rechecks"].items():
        body.append(f"| [{key}](replays/{key}.json) | {data['delta']:+d} "
                    f"| {'、'.join(map(str, data['replay']))} | {data['disputed']} |")
    body.extend(["", "## 全部设置", "",
                 "验证列为训练记录中各次最佳验证分的均值 ± 训练间样本标准差。末段为每次最后 10 轮的平均验证分再取均值。"
                 "初期损失是训练途中首轮每批交叉熵的算术平均。各侧配方及变体代号以锁定方案为准。",
                 "", "spost 的六次均值仅供核对原始记录。不能拿它与 s 或 apost 的均值相减来替代第 3 项检验。"])
    for f, table in groups.items():
        body.extend(["", "### " + FAMILY[f], "",
                     "| 代号 | 设置 | 训练 % | 验证 % | 末段 % | 首轮损失 | 选中轮均值 |",
                     "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for k, g in table.items():
            notice = "（含未通过的 801，仅描述）" if k == "spost" else ""
            body.append(f"| {k} | {LABELS[k]}{notice} | {g['train']:.3f} | {g['val']:.3f} ± {g['sd']:.3f} "
                        f"| {g['val10']:.3f} | {g['ce1']:.3f} | {g['epoch']:.1f} |")
        if f == "gin":
            for k in result["excluded"]:
                body.append(f"| {k} | {LABELS[k]}，因合成计时触发预算裁剪 | 未跑 | 未跑 | 未跑 | 未跑 | 未跑 |")
    body.extend(["", "## 探索性对照", "",
                 "均为左组减右组。训练、验证分差以百分点计。胜次是左组验证分严格较高的配对次数。"
                 "这些 95% 区间只看训练间波动，未校正，不用它们宣布新的胜负或把各项归因相加。",
                 "", "| 骨架 | 左减右 | 训练 | 验证 | 胜次 | 配对 t 95% |",
                 "| --- | --- | ---: | ---: | ---: | --- |"])
    for f, choices in result["secondary"].items():
        for row in choices:
            if row.get("verdict") == "quarantined":
                body.append(f"| {FAMILY[f]} | {row['left']} − {row['right']} | 不计算 | 不计算 | 不计算 "
                            "| 核验未通过，无法判定 |")
                continue
            body.append(f"| {FAMILY[f]} | {row['left']} − {row['right']} | {fmt(row['train'])} "
                        f"| {fmt(row['delta'])} | {row['wins']}/{len(CONFIRM[f])} | {interval(row['paired95'])} |")
    opt = result["optimizer"]
    body.extend(["", "### 标准 GIN 的配方与激活交互", "",
                 f"保持同一配方时，八步 IF 相对普通 ReLU 的验证分差在普通配方下为 {fmt(opt['a'])} 点"
                 f"（reverse − a），在脉冲配方下为 {fmt(opt['s'])} 点（s − common）。"
                 f"后者减前者为 {fmt(opt['difference'])} 点，配对 t 的未校正 95% 区间为 "
                 f"{interval(opt['paired95'])}。这是学习率和耦合 L2 一起变动的探索性对照。"])
    body.extend(["", "## 激活与残差的体检", "",
                 "取前 512 张训练图，在每处激活先按时间求平均，再统计输出恰为零或恰达上限的比例。"
                 "分母是该种位置合并所有模型编号、层、图、节点与通道后的输出元素数。"
                 "名称相同的位置跨块汇总，可能掩盖首块与后续块的差异，可查[逐次体检](runs.md)。同一个单元在某张图上没发脉冲，并不证明它对所有输入都静默。"
                 "普通 ReLU 没有硬上限。“有效档数”按九档频率的熵取指数，只描述分布，不能解释为分类信息量。",
                 "", "| 骨架 | 锚点 | 位置 | 静默 % | 满档 % | 均方根 | 有效档数 |",
                 "| --- | --- | --- | ---: | ---: | ---: | ---: |"])
    for fam, variants in result["activities"].items():
        for variant in ("a", "s"):
            for site, stats in variants[variant].items():
                high = "无上限" if stats["saturated"] is None else f"{stats['saturated']:.3f}"
                count = "连续" if "perplexity" not in stats else f"{stats['perplexity']:.3f}"
                body.append(f"| {FAMILY[fam]} | {LABELS[variant]} | `{site}` "
                            f"| {stats['silent']:.3f} | {high} | {stats['rms']:.4f} | {count} |")
    body.extend(["", "分块的输入、输出、变化均方根保存在逐次体检中。"
                 "它们使用逐步值，变化指块输出减块输入，也包含残差后归一化的作用。"
                 "静态九档与回灌之间还有替代梯度、重置反传和 BN 更新细节的差异。"
                 "逐步传播相对回灌还会改变后续层的跨步统计和训练梯度。"])
    return "\n".join(body)+"\n"


def runs(items):
    body = ["# 04f 全部训练与体检", "",
            "每行是一个固定配置和训练编号。训练准确率为最佳权重首次体检，验证准确率取训练记录首次最佳轮。"
            "逐图对错仅保留验证位图。训练记录中的在线准确率含训练态随机性，不能替代同模式复测。",
            "", "| 骨架 | 代号 | 编号 | 最佳轮 / 总轮 | 训练 % | 验证 % | 训练记录 | 复测 |",
            "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |"]
    for key, (c, r, p) in items.items():
        path = "../gin-verify/fair/training" if c.old else "training"
        notice = "（核验未通过）" if key == FAILED else ""
        body.append(f"| {FAMILY[c.family]} | {c.variant}{notice} | {c.seed} | {r['selected_epoch']} / {r['epochs']} "
                    f"| {p['train']['correct']/450:.3f} | {r['val_score']:.2f} "
                    f"| [逐轮]({path}/{r['key']}.json) | [体检](probes/{key}.json) |")
    return "\n".join(body)+"\n"


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=REPORT)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    result, items = compute(args.root)
    result["secondary"] = secondary(result["groups"], items)
    result["optimizer"] = optimizer_interaction(result["groups"], items)
    reports = {"summary.json": json.dumps(result, indent=2, allow_nan=False, sort_keys=True)+"\n",
               "summary.md": markdown(result), "runs.md": runs(items)}
    for name, text in reports.items():
        target = args.root / name
        if args.check:
            if target.read_text(encoding="utf8") != text:
                raise ValueError(f"{name} 复算不一致")
        else:
            with target.open("x", encoding="utf8", newline="\n") as fp:
                fp.write(text)
    print("records", len(items), "quarantined", len(result["quarantine"]), "check" if args.check else "created")


if __name__ == "__main__":
    main()
