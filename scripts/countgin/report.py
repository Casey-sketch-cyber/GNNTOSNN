"""只读取 05b 仓库中的匿名文件，生成统计结果和可逐项核对的中文表。"""
import hashlib
import re
import subprocess
import sys
from pathlib import Path

from .base import DATA, PROTOCOL, ROOT, canonical, check, code_version, digest, load_json, need, record
from .isolation import CLOSED, MANIFEST
from .metrics import CONTRASTS, NAMES, evaluate
from .spec import ALL, CANDIDATE, NETS

CONTRAST_NAMES = {
    "plain_gap": "无 D，邻居和 − 均值",
    "explicit_gap": "有 D，邻居和 − 均值",
    "gap_reduction": "给度数前的差 − 给度数后的差",
    "gin_d": "邻居和，加 D 的变化",
    "mean_d": "邻居均值，加 D 的变化",
    "sum_plain_gap": "无 D，邻居和 − 均值",
    "sum_explicit_gap": "有 D，邻居和 − 均值",
    "sum_gap_reduction": "给度数前的差 − 给度数后的差",
    "sum_gin_d": "邻居和，加 D 的变化",
    "sum_mean_d": "邻居均值，加 D 的变化",
    "readout_gin": "换成图求和，邻居和、无 D",
    "readout_mean": "换成图求和，邻居均值、无 D",
    "readout_gind": "换成图求和，邻居和、有 D",
    "readout_meand": "换成图求和，邻居均值、有 D",
    "readout_plain_gap_change": "换成图求和，无 D 的邻居和优势变化",
    "readout_explicit_gap_change": "换成图求和，有 D 的邻居和优势变化",
    "degree_over_size": "度统计树 − 规模树",
    "local_over_degree": "局部统计树 − 度统计树",
}


def check_revision(score, head, parent):
    """报告可增加收据与文字，不得更改计分时已经批准的任何实现。"""
    need(all(re.fullmatch("[a-f0-9]{40}", v) for v in (score, head, parent)), "提交号")

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    git("merge-base", "--is-ancestor", score, head)
    need(git("rev-parse", score+"^") == parent, "计分版本的父提交")
    name = "tasks/05b-score-approved.json"
    need(git("diff", "--name-only", parent, score) == name, "批准计分时有额外改动")
    git("diff", "--quiet", score, head, "--", "scripts/countgin", name,
        "tasks/05b-predict-approved.json")


def verified(root):
    """摘要链从两个审批表和已公开的回执开始。没有访问服务器私有目录的功能。"""
    a, b = [load_json(ROOT/"tasks"/f"05b-{phase}-approved.json") for phase in ("predict", "score")]
    need(all(doc["stage"] == stage and doc["protocol"] == PROTOCOL and
             doc["approved"] == ["Codex", "Claude Opus 5.6", "Gemini 4 Neon"]
             for doc, stage in ((a, "predict"), (b, "score"))), "缺批准记录")
    need(a["manifest"] == b["manifest"] == MANIFEST and a["closed"] == b["closed"] == CLOSED
         and all(a[k] == b[k] for k in ("fit", "fitted", "freeze")), "两阶段审批来源不符")
    receipt = root/"score.sha256"
    need(receipt.is_file() and not receipt.is_symlink() and
         re.fullmatch(rb"[a-f0-9]{64}\n", receipt.read_bytes()), "计分进程的标准输出")
    external = receipt.read_text("ascii").strip()
    links = {}
    data = {}
    for name, expected in (("manifest", MANIFEST), ("fitted", a["fitted"]),
                           ("predicted", b["predicted"]), ("scored", external),
                           ("counts", None), ("trials", None)):
        path = root/f"{name}.json"
        if name in ("counts", "trials"):
            expected = data["scored"][name]
        links[name] = digest(path)
        data[name] = load_json(check(path, expected))
    fit, pred, score = (data[n] for n in ("fitted", "predicted", "scored"))
    need(fit["version"] == a["fit"] and pred["version"] == b["predict"]
         and fit["freeze"] == pred["frozen_models"] == score["freeze"] == b["freeze"]
         and pred["sealed"] == score["sealed"] == b["sealed"]
         and score["predicted"] == b["predicted"] and score["manifest"] == MANIFEST
         and score["labels_opened_once"] and score["closed"] and score["folds"] == 30
         and score["opened"] == [f"{k}/Y{i}.npz" for k in DATA for i in range(10)]
         and fit["started"] < fit["frozen"] < pred["finished"] < score["started"] < score["finish"],
         "阶段衔接或时序")
    need(fit["H_and_Y_unopened"] and fit["all_candidates_verified"]
         and pred["H_closed"] and pred["Y_unopened"] and len(pred["receipts"]) == 60
         and len(fit["tasks"]) == 120, "过程不完整")
    need(score["fragments"] == {f"{k}-{i}.json": hashlib.sha256(canonical(v)+b"\n").hexdigest()
                                for k, folds in data["counts"].items() for i, v in enumerate(folds)},
         "片段摘要")
    check_revision(score["version"], code_version(), b["version"])
    return data, links


def analyze(data):
    out = {}
    need(set(data["counts"]) == set(data["trials"]) == set(DATA), "缺库")
    for key, (name, n, _, _, _) in DATA.items():
        ds = data["manifest"]["datasets"][key]
        switch = ds["switch"]
        sufficient = 5*switch["removed"] >= ds["edges"] and 2*switch["unchanged"] < n
        need(ds["name"] == name and ds["graphs"] == n and switch["sufficient"] == sufficient
             and switch["input_identical"], "图或换边核对")
        need(data["fitted"]["totals"][key] == {"net_screen": 600, "net_final": 450, "classic": 240,
                                                "models": 510}
             and data["predicted"]["totals"][key] == 510 and len(data["trials"][key]) == 1290,
             "计数不一致")
        out[key] = evaluate(data["counts"][key], data["trials"][key], sufficient)
    return out


def signed(d):
    return f"{d:+.3f}" if d else "0.000"


def row(*fields):
    return "| "+" | ".join(map(str, fields))+" |"


def table(rows, *columns):
    rows += ["", row(*columns), row("---", *(["---:"]*(len(columns)-1)))]


def interval(info):
    return f'[{signed(info["lo"])}, {signed(info["hi"])}]'


def status(pair):
    if pair["status"] == "unresolved":
        why = []
        if pair["limited"]:
            why.append("训练受限")
        if not pair["switch_sufficient"]:
            why.append("换边不足")
        return "未定（"+"、".join(why)+"）"
    return {"descriptive": "仅展示", "met": "达标", "missed": "未达标"}[pair["status"]]


def factors(name):
    if name.startswith("readout"):
        return "更换读出"
    if name.startswith("sum_"):
        return "图求和"
    if name.endswith(("_size", "_degree")):
        return "树模型"
    return "图均值"


def render(results):
    need(set(CONTRAST_NAMES) == set(CONTRASTS) and set(NAMES) == set(ALL), "缺表头")
    rows = [
        "# 05b · 三库普通模型全表", "",
        "[研究约定](../../tasks/05b-reddit-gin.md)　[拟合细节](../../tasks/05b-fit.md)　"
        "[数据检查](intake.md)　[逐折计数](counts.json)　[训练记录](trials.json)　"
        "[完整精度与全部折差](summary.json)", "",
        "D 表示额外输入度数。神经网络未标图求和时均用图级均值。"
        "图级读出与邻居聚合是两个独立选择。每折先平均三个单模型的指标，树和核各一份，再对十折等权。"
        "准确率、平衡准确率及签名等权准确率均为百分数。种子波动先在每折对三个编号取样本标准差，再跨折平均。"
        "所有差值单位为百分点。破折号表示不适用。", "",
        "候选固定为 GIN-D。对应对手的准确率差逐折配对，区间为均差 ± t(9,0.975) × √(1/10 + 1/8) "
        "× 折差样本标准差。十折训练集重叠，给出的 95% 区间是经验近似。"
        "未校正多项选择，无跨库确认结论。加粗行标明全表均值最高，不能直接解释为可靠领先。", "",
        "原定 12 个对手和两个组织对照上，达标要求均差至少 +2 点且区间下界大于零，双方训练未受限。"
        "保度换边另须满足改动幅度。其余行只展示差值。平衡准确率和签名加权结果用于敏感性检查。"
        "所有判定按舍入前数值进行。未达标不能证明等效或对手更强。", "",
        "两个 Reddit 库的无 D 邻居均值加图均值分支，在无孤立点、常数输入时理论上给出相同表示。"
        "这种退化来自输入和计算方式，相关差距不能代表对其他强架构的优势。"
        "未定项不计为可靠胜负。这些结论只适用于本轮普通模型与数据，不外推到脉冲网络或所有图任务。"
    ]
    for key, (title, *_rest) in DATA.items():
        x = results[key]
        diag, decision = x["diagnostics"], x["decision"]
        rows += ["", "## "+title, ""]
        label = {"met": "达到条件", "missed": "未达到条件",
                 "unresolved": "未定", "mixed": "未达到条件，另有部分对比未定"}

        def word(goal):
            return label[decision["status"][goal]]
        rows += [f'GIN-D 对 12 个事前对手中有 {len(decision["strong_pass"])} 个达到要求，'
                 f'名单整体{word("strong")}。'
                 f'同输入的邻居求和优势{word("sum")}。'
                 f'两项邻接对照合并判断{word("adjacency")}。', "",
                 "### 分类表现及波动"]
        table(rows, "方法", "准确率", "折间标准差", "平衡准确率", "签名等权", "种子波动", "训练受限")
        order = sorted(ALL, key=lambda m: -x["models"][m]["accuracy"])
        for m in order:
            model = x["models"][m]
            title = NAMES[m]
            if m in decision["top_by_mean"]:
                title = f"**{title}**"
            sd = f'{model["within_fold_sd"]:.3f}' if m in NETS else "—"
            flag = ("是" if diag[m]["limited"] else "否") if m in NETS else "—"
            rows.append(row(title, *(f"{model[q]:.3f}" for q in
                                     ("accuracy", "sd_folds", "balanced", "group")), sd, flag))

        rows += ["", "### GIN-D 减对手", "",
                 "正、平、负按十个折差的符号计。相同输入下与邻居均值-D 比较也用于判断求和优势。"]
        table(rows, "对手", "准确率差", "近似区间", "正 / 平 / 负", "平衡差", "签名差", "判定")
        for m in order:
            if m == CANDIDATE:
                continue
            p = x["paired"][m]
            a = p["accuracy"]
            pos, tie = a["positive"], a["tied"]
            flag = status(p)
            rows.append(row(NAMES[m], signed(a["mean"]), interval(a), f"{pos} / {tie} / {10-pos-tie}",
                            signed(p["balanced"]["mean"]), signed(p["group"]["mean"]), flag))

        rows += ["", "### 度数、邻居聚合、图读出和树模型", "",
                 "换成图求和指图求和减图均值。凡参与的网络有训练受限标记，仅作描述。"
                 "NCI1 的度统计树同时加入节点类别分布。"]
        table(rows, "范围", "比较", "准确率差", "近似区间", "正 / 平 / 负", "受限方法")
        for name, terms in CONTRASTS.items():
            a = x["contrasts"][name]["accuracy"]
            pos, tie = a["positive"], a["tied"]
            flag = "、".join(NAMES[m] for m in x["contrasts"][name]["limited_methods"]) or "无"
            rows.append(row(factors(name), CONTRAST_NAMES[name], signed(a["mean"]), interval(a),
                            f"{pos} / {tie} / {10-pos-tie}", flag))

        rows += ["", "### 选型与训练诊断", "",
                 "网格从 0 到 3，列出入选各配置的折数。T、V 是入选模型最佳轮的训练、验证准确率。"
                 "选轮与停止列列出 25%、50%、75% 分位。计时为全部候选进程内拟合秒数之和，"
                 "不同方法的准备工作、并发与设备不同，不能据此比较实际耗时或能耗。"]
        table(rows, "方法", "参数量", "配置 0/1/2/3", "T", "V", "选轮", "停止", "秒")
        for m in ALL:
            d = diag[m]
            def quartiles(kind):
                return " / ".join(f"{v:g}" for v in d[kind][1:4])
            rows.append(row(NAMES[m], d.get("parameters", "—"), "/".join(map(str, d["selection"])),
                            f'{d["train"]:.3f}', f'{d["valid"]:.3f}', quartiles("selected"),
                            quartiles("stopped"), f'{d["seconds"]:.1f}'))

        rows += ["", "### 训练上限与旧预算回放", "",
                 "确认共 30 次。训练满 200 轮或 T 准确率不比最大类比例高出 2 点的次数，任一达到 15 即受限。"
                 "回放原 100/15 时只使用既有 V 曲线。报告同配置选轮变晚的确认次数及四选一的配置变化折数。"
                 "没有重训或评估旧预算下的外折成绩。"]
        table(rows, "神经网络", "满 200 轮", "接近多数类", "原选轮中位数", "现选轮中位数",
              "选轮变晚 / 30", "配置变化 / 10")
        for m in NETS:
            d = diag[m]
            rows.append(row(NAMES[m], d["at_cap"], d["near_majority"], f'{d["old_selected"][2]:g}',
                            f'{d["selected"][2]:g}', d["selected_later"], d["screen_changed"]))
    return "\n".join(rows)+"\n"


def main(root, dest):
    version = code_version()
    data, links = verified(root)
    results = analyze(data)
    dest.mkdir(mode=0o700)
    record(dest/"summary.json", {"version": version, "inputs": links, "datasets": results})
    with (dest/"tables.md").open("x", encoding="utf8", newline="\n") as fp:
        fp.write(render(results))
    for name in ("summary.json", "tables.md"):
        print(name, digest(dest/name))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
