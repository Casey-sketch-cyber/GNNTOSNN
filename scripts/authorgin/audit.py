"""复查全部候选、轨迹、选择、复训、封存和公开诊断。无外测数据依赖。"""
import math
from pathlib import Path

from countgin.base import check, load_json, need
from .recipes import (ALL, CLASSIC, CS, NETS, REPEATS, SCALES, SCREEN, TRAD,
                      TREE_LIMIT, TREE_WAIT, recipe, selection)


def trajectory(row, nv, network):
    log = row["history"]
    epochs = row["epochs"]
    need(type(epochs) is int and 0 < epochs == len(log), "缺轨迹")
    method, cell = row["method"], row["cell"]
    net = method in NETS
    need(net == network, "混入其他模型")
    cfg = recipe(method, cell) if net else None
    rate = cfg.rate if net else None
    selected, best = 0, None
    for e, values in enumerate(log, 1):
        n, ce = values[:2]
        need(type(n) is int and 0 <= n <= nv and math.isfinite(ce) and ce >= 0., "验证量")
        need(len(values) == (3 if net else 2), "轨迹列数")
        if net:
            rate = cfg.lr(e, selected, rate)
            need(len(values) == 3 and rate == values[2], "学习率")
        if best is None or (-n, ce) < best:
            selected, best = e, (-n, ce)
        if e < epochs:
            need(not (cfg.stop(e, selected) if net else e-selected >= TREE_WAIT), "提前应停止")
    need(row["hits"] == -best[0] and row["loss"] == best[1] and row["best"] == selected,
         "选轮不符")
    if net:
        need(epochs <= cfg.limit and (epochs == cfg.limit or cfg.stop(epochs, selected))
             and row["steps"] == epochs*cfg.updates and row["parameters"] > 0,
             "神经网络停止规则")
        cap = epochs == cfg.limit and (selected >= 333 if cfg.step else not cfg.stop(epochs, selected))
        need(row["capped"] is cap, "触顶标记")
    elif method == "tree":
        need(type(row["finished"]) is bool and epochs <= TREE_LIMIT and
             (row["finished"] or epochs == TREE_LIMIT or epochs-selected >= TREE_WAIT), "树轮次")
        cap = not row["finished"] and epochs == TREE_LIMIT and epochs-selected < TREE_WAIT
        need(row["capped"] is cap, "树上限")
    else:
        need(epochs == 1 and not row["capped"] and row["finished"] is True and
             log == [[row["hits"], 0.]], "核分类器轮次或并列占位")


def result(row, nt, nv, directory, is_net):
    need(type(row["train_hits"]) is int and 0 <= row["train_hits"] <= nt, "训练计数")
    if is_net:
        need(math.isfinite(row["train_loss"]) and row["train_loss"] >= 0, "训练损失")
    need(0 <= row["hits"] <= nv and len(row["weights"]) == 64, "留存记录")
    file = row["file"]
    need(file == Path(file).name and file not in ("", ".", ".."), "路径")
    if directory is not None:
        path = check(directory/file, row["weights"])
        need(path.stat().st_nlink == 1 and path.stat().st_mode & 0o777 == 0o400,
             "权重权限")


def verify_neural(data, name, nt, nv, folder):
    rows = data["rows"]
    trials = rows[:8]
    need([r["cell"] for r in trials] == list(range(8)), "神经候选清单")
    need(all(r["seed"] == SCREEN for r in trials), "筛选号")
    picked = {name: min(trials, key=selection)["cell"]}
    if name == "gin":
        picked["original"] = min(trials[:4], key=selection)["cell"]
    need(data["selected"].keys() == picked.keys(), "主角和参照")
    expected = [(i, s) for i in sorted(set(picked.values())) for s in REPEATS]
    need([(r["cell"], r["seed"]) for r in rows[8:]] == expected, "确认格或重复确认")
    order, init = {}, {}
    for r in rows:
        need(r["method"] == name, "方法错配")
        trajectory(r, nv, True)
        cfg = recipe(name, r["cell"])
        need(r["file"] == f"{name}-{r['cell']}-{r['seed']}.pt", "模型名")
        if cfg.author:
            need(init.setdefault(r["seed"], r["init"]) == r["init"], "作者配对初值")
        key = cfg.batch, r["seed"], r["steps"]
        need(order.setdefault(key, r["draws"]) == r["draws"], "相同步数的抽批配对")
        if folder is not None:
            need(load_json(folder/(r["file"]+".json")) == r, "逐次登记不一致")
            if r["seed"] == SCREEN:
                check(folder/r["file"], r["weights"])
        if r["seed"] in REPEATS:
            result(r, nt, nv, folder, True)
    for family, i in picked.items():
        found = [{k: v for k, v in r.items() if k != "history"}
                 for r in rows[8:] if r["cell"] == i]
        need(data["selected"][family] == found, "确认回执与 V 胜者不一致")
    return data["selected"]


def verify_classic(data, nt, nv, folder):
    need(set(data) == set(CLASSIC), "传统方法不全")
    selected = {}
    for m in CLASSIC:
        trials = data[m]["rows"]
        picked = data[m]["selected"]
        need([r["cell"] for r in trials] == list(range(len(TRAD[m]))), "传统网格")
        for r in trials:
            need(r["method"] == m and r["seed"] == SCREEN, "格号错配")
            trajectory(r, nv, False)
            if folder is not None:
                need(load_json(folder/f"{m}-{r['cell']}.json") == r, "筛选记录不一致")
        winner = min(trials, key=selection)
        need(all(winner[k] == picked[k] for k in winner if k != "history")
             and picked["file"] == m+".pkl", "传统 V 胜者不符")
        result(picked, nt, nv, folder, False)
        selected[m] = [picked]
    return selected


def diagnostics(folds):
    need(len(folds) == 10, "须十折")
    diagnostics = {}
    for m in ALL:
        bucket = [fold["selected"][m] for fold in folds]
        rows = [r for group in bucket for r in group]
        n = len(rows)
        need(n == (10 if m in CLASSIC else 30), "计数")
        picked = [group[0]["cell"] for group in bucket]
        capped = sum(r["capped"] for r in rows)
        weak = sum(100*(r["train_hits"]-fold["majority"]) <= 2*fold["nt"]
                   for fold, group in zip(folds, bucket, strict=True) for r in group)
        reasons = []
        if capped*2 >= n:
            reasons.append("cap")
        if m not in CLASSIC and weak >= 15:
            reasons.append("training")
        boundary_c, boundary_g = 0, 0
        if m in ("svm", "wl", "oa"):
            boundary_c = sum(TRAD[m][i][1] in (CS[0], CS[-1]) for i in picked)
            if boundary_c >= 5:
                reasons.append("C")
        if m == "svm":
            boundary_g = sum(TRAD[m][i][2] in (SCALES[0], SCALES[-1]) for i in picked)
            if boundary_g >= 5:
                reasons.append("gamma")
        c_ends = [sum(TRAD[m][i][1] == c for i in picked)
                  for c in (CS[0], CS[-1])] if m in ("wl", "oa", "svm") else []
        g_ends = [sum(TRAD[m][i][2] == g for i in picked)
                  for g in (SCALES[0], SCALES[-1])] if m == "svm" else []
        need(sum(c_ends) == boundary_c and sum(g_ends) == boundary_g, "外端点计数")
        diagnostics[m] = dict(trials=n, choices=picked, limited=reasons, weak=weak,
                              c_low_high=c_ends, gamma_low_high=g_ends,
                              cap=capped, edge_c=boundary_c, edge_gamma=boundary_g,
                              steps=sum(r.get("steps", 0) for r in rows),
                              seconds=sum(r["seconds"] for r in rows))
    return diagnostics
