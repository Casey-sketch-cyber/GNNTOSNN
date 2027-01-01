"""生成 04p 的逐编号表和区间。只依赖匿名训练记录及版本锁。"""
from __future__ import annotations

import gzip
import hashlib
from pathlib import Path
import sys

from direct_export import read
from direct_guard import write_record
from gin_noise import require
from gnn2snn.teachers.state import sha256
from layer_check import verify
from layer_data import project
from layer_heads import Job, SEEDS, TAGS
from layer_results import TRAIN, archived, locked, unpack
from layer_stats import ALL, AUX, DRAWS, EXTRA, MAIN, evaluate

LABEL = {"positive": "正向", "negative": "反向", "unclear": "未定",
         "descriptive": "描述"}
MECH = {"s": "IF", "grid": "九档", "a": "ReLU"}


def interval(values):
    return f"[{values[0]:+.4f}, {values[1]:+.4f}]".replace("-", "−")


def title(expr):
    t = expr.split()
    if len(t) == 2:
        return f"{t[0]}−{t[1]}"
    return f"({t[0]}−{t[1]})−({t[2]}−{t[3]})"


def profile(rows, tag, phase):
    data = [rows[Job(tag, s).key]["diagnostic"][phase] for s in SEEDS]
    if not data[0]:
        return "—"
    return " / ".join(f"{sum(d['norm'][i] for d in data)/8:.5f}" for i in range(5))


def tables(rows, report):
    lines = [
        "# 04p · CIFAR10-SP 固定验证集结果", "",
        "[解读](summary.md) · [事前方案](../../tasks/04p-layer-heads.md) · "
        "[逐编号](runs.md) · [机器统计](summary.json)", "",
        "原训练集 45,000 张，原验证集 V 5,000 张，8 个编号。V 参与选轮，未评外部测试。"
        "单项报告 V 均值、编号间样本标准差和同一权重关闭 dropout 后的训练均值。", "",
        "I 为 IF，R 为 ReLU，Z 为静态九档。O 为原分类器，L 为末层单头，X 为末层五头，"
        "M 为不同深度五头。L、X、M 取图均值。U 改用图求和，S 再除以 100，T 再改为 20% "
        "分支 dropout 和零 L2。a 为此前选出的普通配方，G 开头为标准 GIN。", "",
        "## 全部配置", "",
        "|编号|主体与激活|参数量|分支 dropout|L2|学习率|训练 %|V %|V 标准差|最少至最多轮|失训|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for tag in TAGS:
        job = Job(tag, SEEDS[0])
        cfg = job.config()
        p = report["arms"][tag]
        group = [rows[Job(tag, s).key]["training"] for s in SEEDS]
        epochs = [t["epochs"] for t in group]
        n, = {t["parameters"] for t in group}
        lines.append(f"|{tag}|{job.family.upper()} {MECH[job.kind]}|{n:,}|{job.percent}%|"
                     f"{cfg.decay:.4f}|{cfg.lr:.3f}|{p['train']:.4f}|{p['validation']:.4f}|"
                     f"{p['sd']:.4f}|{min(epochs)}–{max(epochs)}|{'、'.join(p['flag']) or '无'}|")
    for name, subset in (("主检，97.5% 区间", MAIN), ("登记的描述对照，95% 区间", AUX),
                         ("补充描述，95% 区间", EXTRA)):
        lines += ["", "## "+name, "", "差值单位为百分点。正数表示左边更高。"
                  "交叉重抽对编号和图分别有放回抽样。胜平负按每个编号在完整 V 上的差值计。"
                  "标记列含每份正确数 ±1 张后可能触发的失训组。", "",
                  "|对照|均差|胜 / 平 / 负|交叉重抽|Welch|保护后均差|保护后交叉|保护后 Welch|标记|判定|",
                  "|---|---:|---:|---|---|---|---|---|---|---|"]
        for expr in subset:
            r = report["comparisons"][expr]
            g = r["guarded"]
            count = " / ".join(map(str, r["win_tie_loss"]))
            lines.append(f"|{title(expr)}|{r['delta']:+.4f}|{count}|"
                         f"{interval(r['crossed']['adjusted'])}|{interval(r['welch']['adjusted'])}|"
                         f"{interval(g['delta'])}|{interval(g['crossed'])}|{interval(g['welch'])}|"
                         f"{'、'.join(g['flags']) or '无'}|{LABEL[r['verdict']]}|")
    return "\n".join(lines)+"\n"


def profiles(rows):
    lines = ["# 读出权重允许区分不同深度吗", "",
             "这是只看权重的补充诊断，不读取图像，不改变主检。设输入嵌入为 h₀，第 j 个残差增量为 Δⱼ。"
             "图级线性池化和时间平均能与线性映射交换。把各层状态展开，"
             "作用在 Δⱼ 上的矩阵等于从第 j 个状态到末状态的读出矩阵之和。"
             "输入嵌入的系数为全部矩阵之和。L、X 只能为五个来源使用同一矩阵。", "",
             "下表每格按 h₀、Δ₁、Δ₂、Δ₃、Δ₄ 排列。移除对所有类别加同一分数的部分，"
             "按设定除以输出缩放分母，给出 Frobenius 范数的 8 个编号均值。"
             "变化度为五个矩阵分别减去它们的平均矩阵后，整体范数与原整体范数的比值，再对编号平均。"
             "未乘节点特征或图规模，不能当作各层对准确率的贡献率。图均值和图求和的数值不可直接相比。"
             "原分类器含非线性，不列在这里。", "",
             "|组别|初始矩阵范数|选中矩阵范数|初始变化度|选中变化度|", "|---|---|---|---:|---:|"]
    for tag in TAGS:
        if tag[1] == "O":
            continue
        data = [rows[Job(tag, s).key]["diagnostic"] for s in SEEDS]
        stats = [sum(d[phase]["depth_variation"] for d in data)/8 for phase in ("initial", "selected")]
        lines.append(f"|{tag}|{profile(rows, tag, 'initial')}|{profile(rows, tag, 'selected')}|"
                     f"{stats[0]:.5f}|{stats[1]:.5f}|")
    return "\n".join(lines)+"\n"


def runs(rows):
    lines = ["# 04p · 全部 184 次拟合和同卡重载", "",
             "每组均来自同一批八个编号。完整初值、重载记录、逐轮指标、打乱流、断点及选中权重的"
             "摘要见[压缩记录](records.json.gz)。耗时是各进程有效训练时间，包含同时运行时的竞争。", "",
             "|配置|编号|卡|总轮|选中轮|训练正确 / 45000|V 正确 / 5000|V %|分钟|权重 SHA-256 前 12 位|",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for a in TAGS:
        for s in SEEDS:
            item = rows[Job(a, s).key]
            u, v = item["training"], item["reload"]
            lines.append(f"|{a}|{s}|{u['card']}|{u['epochs']}|{v['epoch']}|{v['train']}|"
                         f"{v['val']}|{v['val']/50:.2f}|{u['elapsed_seconds']/60:.2f}|"
                         f"{v['weights'][:12]}|")
    return "\n".join(lines)+"\n"


def compute(base):
    audit = read(base/"audit.json")
    require(audit["training"] == TRAIN and audit["runs"] == audit["validation_matches"]
            == audit["checkpoint_matches"] == 184 and audit["test_evaluations"] == 0,
            "核对标识错误")
    require(audit["files"] == {f: sha256(base/f) for f in ("registration.json", "records.json.gz")},
            "归档摘要改变")
    path = base/"records.json.gz"
    with gzip.open(path, "rb") as f:
        require(hashlib.sha256(f.read()).hexdigest() == audit["uncompressed_sha256"], "解压摘要有误")
    rows = archived(path)
    hits, train = unpack(read(base/"registration.json"), rows)
    report = evaluate(hits, train)
    require(len(report["comparisons"]) == len(ALL) and report["draws"] == DRAWS, "对照覆盖")
    checked = verify(rows, report)
    outputs = {"tables.md": tables(rows, report), "runs.md": runs(rows), "depth.md": profiles(rows)}
    return report, checked, outputs


def main():
    head = locked()
    if sys.argv[1:] == ["publish"]:
        base = project()/"export"
        require(not (base/"summary.json").exists(), "已有统计")
        report, checked, outputs = compute(base)
        write_record(base/"summary.json", report)
        for name, value in outputs.items():
            with (base/name).open("x", encoding="utf8", newline="\n") as h:
                h.write(value)
        write_record(base/"verified.json", dict(commit=head, summary=sha256(base/"summary.json"),
                                               audit=sha256(base/"audit.json"), checked=checked))
        print(report["multilayer"], report["interaction"], len(report["comparisons"]))
    elif sys.argv[1:] == ["verify"]:
        base = Path("results/layer-heads")
        report, checked, outputs = compute(base)
        old = read(base/"verified.json")
        require(report == read(base/"summary.json") and old["checked"] == checked
                and old["summary"] == sha256(base/"summary.json")
                and old["audit"] == sha256(base/"audit.json")
                and all(value == (base/k).read_text(encoding="utf8") for k, value in outputs.items()),
                "表格或汇总与归档不一致")
        print("verified", len(report["arms"]), len(report["comparisons"]))
    else:
        raise SystemExit("显式指定 publish 或 verify")


if __name__ == "__main__":
    main()
