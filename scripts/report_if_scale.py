"""04n 只从封存文件生成统计与全量表。check 在原环境复核，不触碰图、断点或模型。"""
import argparse
import json
import re
from pathlib import Path

import if_scale_stats as stats
import if_scale_verify as independent
from direct_export import read
from gin_noise import require
from gin_noise_sources import lf
from if_scale_model import LOCK, PLAN_SHA, PROBE_RESULT, REPORT, TAGS

APPROVAL = Path("tasks/04n-training-reviewed.json")
RELEASE = Path("tasks/04n-holdout-reviewed.json")


def validate_release(root, approval, commit, pressure):
    require(approval["commit"] == commit and approval["frozen"] == lf(root/"frozen.json")
            and approval["registration"] == lf(root/"registration.json")
            and approval["approved"] == ["Codex", "Claude Opus 5.6", "Gemini 4 Neon"]
            and approval["pressure_manifest"] == pressure["manifest_sha256"]
            and approval["count"] == read(root/"frozen.json")["count"]
            and approval["train_exit"] == 0 and approval["mode_before_release"] == "000"
            and re.fullmatch("[0-9a-f]{40}", approval["analysis_commit"]),
            "训练、冻结、共用记录或三方复核不一致")


def interval(limits):
    return f"[{limits[0]:+.3f}, {limits[1]:+.3f}]"


def expression(w):
    return "".join((" + " if i and v > 0 else " − " if v < 0 else "")+k
                   for i, (k, v) in enumerate(w.items()))


def render_results(result):
    rows = [
        "# CIFAR10-SP 全部配方与预先登记的比较",
        "",
        "[结论](summary.md) · [逐次结果](runs.md) · [算法与复核](REPRODUCE.md) · "
        "[原始统计](summary.json) · [任务书](../../tasks/04n-if-output-training.md)",
        "",
        "每组八个编号，准确率为百分数。F 为 35,000 张训练图在评估态下的成绩，"
        "V 为选轮的 5,000 张图，U 为模型冻结后各评一次的 5,000 张内部留出图。"
        "U 曾在更早的项目中用过。标准差按编号计算，分母为 7。",
        "",
        "|模型|F 均值|V 均值|U 均值|U 标准差|疑似失训（原始 / 保护后）|",
        "|---|---:|---:|---:|---:|---|",
    ]
    tags = TAGS if result["with_g"] else TAGS[:-1]
    for tag in tags:
        g = result["groups"][tag]
        notes = ["、".join(result[k].get(tag, [])).upper() or "无"
                 for k in ("impaired", "impaired_sensitive")]
        rows.append(f"|{tag}|{g['f_mean']:.4f}|{g['v_mean']:.4f}|{g['u_mean']:.4f}|"
                    f"{g['u_sd']:.4f}|{' / '.join(notes)}|")
    rows.extend([
        "",
        "A、I、R、B 均为八步 IF，依次是原版、读出初值除以 100、初值乘 100 后输出除以 100、"
        "仅输出除以 100。X2 与 X8 把原 IF 输出分别乘 2 与 8。X8 始终属于定尺不稳的探索项。"
        "P、P2、P8 为 20% 分支 dropout 的普通 GCN，输出依次乘 1、2、8，"
        "读出 L2 按等效参数匹配。C 是零 dropout、零 L2 的普通版。"
        + ("G 仅把 A 读出中两层 IF 的 ATan α 从 2 换为 0.5。" if result["with_g"] else "预算未纳入 G。"),
        "",
        "各式按 U 准确率计算，单位为百分点。胜、平、负按同编号的线性组合正、零、负统计。"
        "区间保留三位小数，所有判定使用未舍入值。主检与第二层两侧 α 为 0.05/3，"
        "描述项仅用名义 95% 区间。交叉重抽同时对齐编号与图，Welch 另按独立组核算。"
        "区间跨零时，只有预定的两区间全在 (−1, 1) 内等条件同时满足，才可判实用相当。",
    ])
    specs = stats.contrasts(result["with_g"])
    for i, (spec, t) in enumerate(zip(specs, result["tests"], strict=True)):
        require(spec == t["weights"], "对照名称与比较错位")
        if i in (0, 3, 9):
            rows.extend(["", "## "+{0: "三项主检", 3: "第二层合取", 9: "描述性比较"}[i], ""])
            if i == 3:
                for tag in ("gcn-X2", "gcn-X8"):
                    gate = result["gates"][tag]
                    note = ("未开启。列出区间供核对。" if not gate["second_open"] else
                            "已开启，三项均通过。" if gate["all_three"] else "已开启，未全部通过。")
                    rows.extend([f"**{tag}** 对原 IF 的主检为“{gate['first']}”。路径{note}", ""])
            rows.extend(["|序号|对照|均值差|胜/平/负|交叉重抽|Welch|判定|",
                         "|---:|---|---:|---:|---|---|---|"])
        level = t["sensitivity"]["level"]
        deltas = t["paired_delta"]
        wins = sum(d > 0 for d in deltas)
        ties = deltas.count(0.)
        label = t.get("verdict", "仅描述") if t.get("open", True) else "未开启"
        rows.append(f"|{i+1}|{expression(spec)}|{t['delta']:+.4f}|{wins}/{ties}/{8-wins-ties}|"
                    f"{interval(t['crossed'][level])}|{interval(t['welch'][level])}|{label}|")
    rows.extend([
        "", "## 每份 U 允许偏差一张图的敏感性检查", "",
        "前九项列出原始和保护后的数值判断。关闭路径的这些数字只作核算，不产生第二层结论。"
        "其余项只列数值。两组差值区间向外各放宽 0.04 点，四组为 0.08 点。"
        "Welch 另用标准差上界与自由度下界。这是重抽端点的扰动检查，"
        "不保证覆盖任意错图位置在每一次重抽中的所有变化。", "",
        "|序号|重抽种子|点差范围|交叉重抽|Welch|原始 / 保护后|",
        "|---:|---:|---|---|---|---|",
    ])
    for i, t in enumerate(result["tests"], 1):
        safe = t["sensitivity"]
        note = t["raw"]+" / "+safe["verdict"] if i <= 9 else "仅描述"
        rows.append(f"|{i}|{t['seed']}|{interval(safe['points'])}|{interval(safe['crossed'])}|"
                    f"{interval(safe['welch'])}|{note}|")
    return "\n".join(rows)+"\n"


def render_runs(result):
    rows = [
        "# 每个训练编号的选轮、损失和准确率", "",
        "[结论](summary.md) · [逐项比较](tables.md) · [指标说明](REPRODUCE.md)", "",
        "每个编号独立训练，奇数在物理卡 0，偶数在物理卡 1。选轮取第一次达到最高验证正确数的轮次。"
        "降率列是首次**使用**较小学习率的轮次，若无则记“无”。损失分别为当轮训练和验证交叉熵。"
        "F、V、U 的单位均为 %。点击编号核对训练记录，点击分数核对同卡重载或单次留出凭据。",
    ]
    for tag in (TAGS if result["with_g"] else TAGS[:-1]):
        info = result["groups"][tag]
        rows.extend(["", "## "+tag, "",
                     "|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|",
                     "|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for j, (trace, seed) in enumerate(zip(info["traces"], result["seeds"], strict=True)):
            key = trace["key"]+".json"
            p, q = trace["first_loss"], trace["best_loss"]
            values = [f"[{info[s][j]:.4f}](records/{folder}/{key})"
                      for s, folder in (("f", "reload"), ("v", "reload"), ("u", "holdout"))]
            rows.append(f"|[{seed}](records/training/{key})|{trace['epochs']}|{trace['best']}|"
                        f"{trace['decay'] or '无'}|{p[0]:.5f} / {p[1]:.5f}|"
                        f"{q[0]:.5f} / {q[1]:.5f}|{'|'.join(values)}|")
    return "\n".join(rows)+"\n"


def validate_identity(root, result):
    sign = read(APPROVAL)
    profile = sign["profile_sha256"]
    require(sign["commit"] == result["commit"] and sign["plan_commit"] == LOCK
            and sign["probe_sha256"] == PROBE_RESULT and sign["plan_sha256"] == PLAN_SHA
            and sign["profile_exit"] == 0 and sign["with_g"] is result["with_g"]
            and sign["registration"] == lf(root/"registration.json")
            and all(profile[k] == lf(root/k) for k in ("profile0.json", "profile1.json", "budget.json")),
            "训练审批与实际登记不一致")


def verify(root, result, draws=50000):
    matrices, counts = independent.from_files(root, result)
    return independent.verify(result, matrices, counts, draws)


def as_json(obj):
    return json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True)+"\n"


def output(result, checked):
    return {"summary.json": as_json(result), "verified.json": as_json(checked),
            "tables.md": render_results(result), "runs.md": render_runs(result)}


def check():
    root = REPORT/"records"
    receipt = read(REPORT/"receipt.json")
    pressure = read(REPORT/"pressure.json")
    release = read(RELEASE)
    validate_release(root, release, receipt["commit"], pressure)
    require(receipt["analysis_commit"] == release["analysis_commit"]
            and receipt["approval_sha256"] == lf(RELEASE)
            and re.fullmatch("[0-9a-f]{40}", receipt["export_commit"]),
            "统计版本或解封复核不符")
    result = stats.archived()
    validate_identity(root, result)
    status = verify(root, result)
    for name, body in output(result, status).items():
        require((REPORT/name).read_text(encoding="utf8") == body, name+" 无法复现")
    require(receipt["pressure"] == lf(REPORT/"pressure.json")
            and pressure["commit"] == result["commit"] and pressure["frozen"] == result["frozen"]
            and pressure["events"] == sum(c["events"] for c in pressure["cards"])
            and receipt["release"] == lf(root/"release.json") and receipt["count"] == result["count"]
            and receipt["train_exit"] == receipt["profile_exit"] == 0, "收据或共用记录不符")
    print(as_json(status), end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("check",))
    parser.parse_args()
    check()
