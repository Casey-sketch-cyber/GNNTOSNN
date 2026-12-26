"""仅从已有的 04、阶段 0 记录还原旧图。零推理，不加载数据或权重。"""
import argparse
import json
from pathlib import Path
from statistics import mean

BASE = Path(__file__).resolve().parents[1] / "results"
NOTE = BASE / "gin-dose/earlier-gains.md"
DATA = ("cifar10-sp", "mnist-sp")
BACKBONES = ("gin", "gcn", "monet")
IDS = (12, 35, 41, 95)
BOTH = (41, 95)


def record(ds, model, steps, number):
    key = f"seed{number}.json"
    folder = (BASE/"direct/trained"/ds/model/f"T{steps}" if steps else
              BASE/"stage0/teachers"/ds/model)
    r = json.loads((folder/key).read_bytes())
    if (r["config"]["dataset"], r["config"]["model"], r["seed"], r["selection"]) != (
            ds, model, number, "best_validation" if steps else "last"):
        raise ValueError("旧训练来源或选轮改变")
    history = r["history"]
    if len(history) != r["epochs"] or len(history) < 100:
        raise ValueError("逐轮轨迹不足")
    tests = round(100*r["test_score"])
    v = [round(50*x["val_score"]) for x in history]
    if (abs(tests-100*r["test_score"]) > 1e-7 or
            any(abs(k-50*x["val_score"]) > 1e-7 for k, x in zip(v, history, strict=True)) or
            (v.index(max(v))+1 if steps else len(v)) != r["selected_epoch"]):
        raise ValueError("旧记录的计数或选轮不吻合")
    return tests, 2*max(v), 2*max(v[:100])


def group(ds, model, steps):
    seeds = BOTH if steps == 8 or model == "monet" else IDS
    spiking = {k: record(ds, model, steps, k) for k in seeds}
    ordinary = {k: record(ds, model, 0, k) for k in IDS}
    delta = {k: [x-y for x, y in zip(s, ordinary[k], strict=True)]
             for k, s in spiking.items()}
    original = mean(row[0] for row in spiking.values()) - mean(row[0] for row in ordinary.values())
    return dict(old=original, by_id=delta, shared=mean(delta[i][0] for i in BOTH),
                val=mean(delta[i][1] for i in BOTH), first=mean(delta[i][2] for i in BOTH))


def sign(u):
    # 单位为 1/100 个百分点。0.0005 的半刻度按绝对值进位。
    return ("+" if u >= 0 else "−")+f"{(int(abs(u)*10+.5)/1000):.3f}"


def report():
    line = ["# 原实验里脉冲给标准 GIN 增加了多少", "",
            "[原图对应的测试表](../direct/summary.md)按普通减脉冲列分差。本页改为脉冲减普通，正数代表脉冲更高。"
            "增量差为 GIN 的增量减去 GCN 的增量。单位均为百分点，先按正确整数求差再舍入。"
            "仅核算历史记录，未重新评测或改选模型。", "",
            "## 旧图与按四步、八步共有编号对照", "",
            "原图使用四份普通记录和两份或四份脉冲记录。后三列统一限制两侧都用编号 41、95。"
            "测试列沿用已封存的测试分，普通取末轮，脉冲取首次最佳验证轮。"
            "验证列由两边的逐轮历史各自取最大值，另在前 100 轮内重复这个计算。"
            "验证分只反映选择时的表现，不代替测试分。", "",
            "| 数据集 | 步数 | 项目 | 原图测试 | 共同编号测试 | 最佳验证 | 前 100 轮最佳验证 |",
            "| --- | ---: | --- | ---: | ---: | ---: | ---: |"]
    seeds = []
    window = []
    for ds in DATA:
        totals = {}
        for t in (4, 8):
            groups = {k: group(ds, k, t) for k in (BACKBONES if t == 4 else BACKBONES[:2])}
            a, b = groups["gin"], groups["gcn"]
            totals[t] = groups
            fields = ("old", "shared", "val", "first")
            titles = {"gin": "GIN", "gcn": "GCN", "monet": "MoNet"}
            items = [(titles[k], [g[f] for f in fields]) for k, g in groups.items()]
            items.append(("GIN − GCN", [a[f]-b[f] for f in fields]))
            for label, values in items:
                line.append(f"| {ds.upper()} | {t} | {label} | "+" | ".join(map(sign, values))+" |")
            for i, first in a["by_id"].items():
                second = b["by_id"][i]
                seeds.append(f"| {ds.upper()} | {t} | {i} | "+
                             " | ".join(map(sign, (first[0], second[0], first[0]-second[0],
                                                    first[1]-second[1], first[2]-second[2])))+" |")
        g, c = (totals[8][k]["shared"]-totals[4][k]["shared"] for k in BACKBONES[:2])
        window.append(f"| {ds.upper()} | {sign(g)} | {sign(c)} | {sign(g-c)} |")
    line += ["", "## 对同一组脉冲编号，从四步加到八步", "",
             "仅看 41、95 两个编号的既有测试结果。两边减去相同普通基线，步数间再相减时基线抵消。", "",
             "| 数据集 | GIN 八步减四步 | GCN 八步减四步 | GIN − GCN |",
             "| --- | ---: | ---: | ---: |", *window, "",
             "## 逐编号核算", "",
             "每行只用同编号的普通及脉冲记录。不同数据集重复使用编号，四步和八步共用各自数据集与架构的普通基线。"
             "同号也不保证两种骨架有相同初值、打乱、训练时长或搜索机会。"
             "这些行不能当作独立重复，不能据此做符号检验或宣称显著。", "",
             "| 数据集 | 步数 | 编号 | GIN 测试 | GCN 测试 | 测试增量差 | 最佳验证增量差 | 前 100 轮验证增量差 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
             *seeds, "", "原件可查[阶段 0 标准教师](../stage0/teachers/)和[04 脉冲训练](../direct/trained/)。"
             "运行 [python -B scripts/earlier_gin_gains.py --check](../../scripts/earlier_gin_gains.py) 可核对全文。"
             "本页是看过原图后的描述性复核，与[新实验方案](../../tasks/04j-codex-gin-dose.md)分开。", ""]
    return "\n".join(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    if parser.parse_args().check:
        if NOTE.read_text(encoding="utf8") != report():
            raise ValueError("旧图复算不一致")
    else:
        with NOTE.open("x", encoding="utf8", newline="\n") as out:
            out.write(report())
