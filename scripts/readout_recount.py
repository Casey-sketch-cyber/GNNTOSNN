"""从 04o 白名单内的匿名逐份记录独立核算筛选、位图、岭系数选择与各类均值。"""
from itertools import product
from statistics import mean, stdev

import numpy as np

from direct_export import read
from gcn_scale_verify import close
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash
from readout_verify import verify

NETWORKS = "IO IL ID IH RO RL ZO ZL".split()
TUNED = "IL ZO ZL RO RL".split()
PROBES = {"m0": 146, "branches": 146, "sum": 146, "separate": 730, "B": 3796, "T": 4234, "P": 4234}
PENALTIES = [.0001, .001, .01, .1, 1., 10.]


def check_means(group, records):
    for k, v, unit in zip("rvw"[:len(records)], records, (300, 50, 50)[:len(records)], strict=True):
        value = group[k]
        require(value["count"] == v, "逐号正确数与报告不符")
        close(value["mean"], mean(v)/unit)
        close(value["sd"], stdev(v)/unit)
        if len(records) == 3:
            close(group["first8"][k], mean(v[:8])/unit)
    close(group["train_val_gap"], mean(records[0])/300-mean(records[1])/50)
    if len(records) == 3:
        close(group["train_w_gap"], mean(records[0])/300-mean(records[2])/50)


def check_center(group, rows):
    for field in ("before", "after", "gain", "loss", "changed"):
        numbers = [r[field] for r in rows]
        require(group[field] == numbers, "固定均值后的改判数错误")
        close(group["mean"][field], mean(numbers)/50)
    require(all(r["after"]-r["before"] == r["gain"]-r["loss"]
                and r["gain"]+r["loss"] <= r["changed"] <= 5000 for r in rows), "改判记录矛盾")
    close(group["after_minus_before"], (mean(group["gain"])-mean(group["loss"]))/50)


def check_penalty(name, group, rows):
    reports = [row["ridge"][name] for row in rows]
    scores = [r["correct"] for r in reports]
    winning = [max(zip(count, PENALTIES, strict=True))[1] for count in scores]
    require(all(q["features"] == PROBES[name] and q["penalties"] == PENALTIES
                and q["selected"] == best for q, best in zip(reports, winning, strict=True))
            and group["penalty"] == dict(features=PROBES[name], grid=PENALTIES, selected=winning,
                used=[q["used"] for q in reports], inner_correct=scores, low=winning.count(.0001),
                high=winning.count(10.)), "岭选择或边界次数错误")
    return [[r[part] for r in reports] for part in ("train", "val")]


def check_old(probe, report):
    require(set(report) == set("APC"), "旧对照不全")
    for arm in "APC":
        group = report[arm]
        keys = [f"response-gcn-{arm}-s{i}" for i in range(1011, 1019)]
        rows = [read(probe/"reports"/(k+".json")) for k in keys]
        require(group["seeds"] == [r["seed"] for r in rows] == list(range(1011, 1019))
                and [r["key"] for r in rows] == keys, "旧模型编号错误")
        check_means(group["original"], [[r[z] for r in rows] for z in ("train", "val")])
        for k in ("m0", "branches", "sum", "separate"):
            ridge = group["ridge"][k]
            check_means(ridge, check_penalty(k, ridge, rows))
        check_center(group["fixed_v"], [r["fixed_v"] for r in rows])
        require(set(group["refit"]) == ({"original", "continuous"} if arm == "A"
                                        else {"original"}), "旧模型重拟合类型错误")
        for key, refit in group["refit"].items():
            require(refit["parameters"] == 13765 and refit["epochs"] == 40, "重拟合参数量或轮数错")
            check_means(refit, [[r["refit"][key][k] for r in rows] for k in ("train", "val")])


def code(tag, p, l2, seed):
    return f"read-{tag}-p{p:02d}-w{l2}-s{seed}"


def trajectory(fit, name, commit):
    t = read(fit/"training"/(name+".json"))
    r = read(fit/"reload"/(name+".json"))
    rows = t["history"]
    # 直接从逐轮的整数正确数取最早峰值。
    scores = [round(row["val_score"]*50) for row in rows]
    epoch = scores.index(max(scores))+1
    require(t["key"] == name == r["key"] and t["commit"] == commit
            and r["training"] == content_hash(t) and r["weights"] == t["weights_sha256"]
            and r["val"] == max(scores) and r["epoch"] == t["selected_epoch"] == epoch
            and rows[epoch-1]["epoch"] == epoch and t["epochs"] == len(rows)
            and r["card"] == t["card"] == (int(name.rsplit("s", 1)[1])-1) % 2, "训练峰值或卡错位")
    return t, r


def screen(fit, report):
    selected = read(fit/"selected.json")
    counts, best = {}, {}
    for tag in TUNED:
        items = report["screen"][tag]
        decays = [0, 1, 3] if tag.startswith("R") else [0, 1]
        options = []
        for (p, w), row in zip(product([0, 10, 20], decays), items["grid"], strict=True):
            keys = [code(tag, p, w, i) for i in (1101, 1102)]
            reloads = [trajectory(fit, k, report["train"])[1] for k in keys]
            require((row["percent"], row["l2_index"]) == (p, w), "筛选顺序错误")
            check_means(row, [[r[s] for r in reloads] for s in ("train", "val")])
            counts.update({k: r["val"] for k, r in zip(keys, reloads, strict=True)})
            options.append((sum(counts[k] for k in keys), -p, -w))
        _, a, b = max(options)
        best[tag] = [-a, -b]
        require(items["selected"] == best[tag] and items["percent_boundary"] == (-a in (0, 20))
                and items["max_l2_index"] == max(decays) and items["l2_boundary"] == (-b in (0, max(decays)))
                and [r["win"] for r in items["grid"]] == [q == max(options) for q in options],
                "入选配方或边界错误")
    require(len(counts) == 72 == selected["count"] and counts == selected["counts"]
            and best == selected["chosen"] and set(report["screen"]) == set(best), "筛选清单错误")
    return best


def decode(row):
    raw = bytes.fromhex(row["bitmap"])
    vector = [(x >> j) & 1 for x in raw for j in range(8)]
    require(len(vector) == 5000 and sum(vector) == row["correct"], "逐位重数不符")
    return vector


def from_files(root, report):
    fit, probe, evaluation = (root/k for k in ("fit", "probes", "evaluation"))
    trained = read(fit/"frozen.json")
    frozen = read(probe/"frozen.json")
    seal = read(evaluation/"seal.json")
    release = read(fit/"release.json")
    joint = read(evaluation/"joint.json")
    require(report["seal"] == lf(evaluation/"seal.json") and seal["release"] == lf(fit/"release.json")
            and joint["models"] == content_hash(trained) and joint["features"] == content_hash(frozen)
            and release["joint"] == seal["joint"] == content_hash(joint)
            and trained["frozen_ns"] < frozen["frozen_ns"] < joint["joint_ns"] < release["start_ns"]
            < seal["done_ns"] and report["inputs"] == content_hash(read(fit/"data.json")),
            "冻结次序或指纹被改动")
    for path, obj, field in ((fit, trained, "train"), (probe, frozen, "probe"),
                             (evaluation, seal, "commit")):
        require(report[field] == joint[field] == obj["commit"] and
                all(lf(path/k) == s for k, s in obj["files"].items()), "封存记录或来源摘要不符")
    best = screen(fit, report)
    check_old(probe, report["old"])
    n = 16 if read(fit/"budget.json")["extra"] else 8
    aliases, raw, numbers, metrics, order = {}, {}, {}, [], set()

    def collect(tag, rv, scores):
        raw[tag] = np.array([decode(row) for row in scores], dtype=np.int8)
        values = rv+[raw[tag].sum(axis=1).tolist()]
        numbers[tag] = np.array(values, dtype=np.int64).T
        check_means(report["groups"][tag], values)

    for tag in [t+"0" for t in NETWORKS]+[t+"*" for t in TUNED]:
        group = report["groups"][tag]
        total = n if tag in ("IO0", "IL0", "IL*", "RO*", "RL*") else 8
        seeds = list(range(1111, 1111+total))
        p, w = best[tag[:2]] if tag.endswith("*") else (0, 0)
        keys = [code(tag[:2], p, w, i) for i in seeds]
        aliases[tag] = keys
        require(group["seeds"] == seeds and (group["percent"], group["l2_index"]) == (p, w)
                and group.get("alias") == (tag[:2]+"0" if tag.endswith("*") and p == w == 0
                                           else None), "确认配方与筛选不符")
        rows, scores, probes = [], [], []
        for i, k in enumerate(keys):
            t, r = trajectory(fit, k, report["train"])
            rows.append(r)
            h = read(evaluation/"captured"/(k+".json"))
            result = read(evaluation/"scores"/(k+".json"))
            require(h["weights"] == r["weights"] and h["key"] == k == result["key"]
                    and h["best"] == group["best"][i] == r["epoch"] and h["card"] == r["card"]
                    and h["training"] == r["training"] and h["rows"] == 5000
                    and result["captured"] == content_hash(h) and group["epochs"][i] == t["epochs"]
                    and group["parameters"] == t["parameters"], "留出模型与训练登记不符")
            order.add(h["labels"])
            scores.append(result["result"])
            if tag == "IO0" or tag.startswith("IL"):
                q = read(probe/"reports"/(k+".json"))
                require(q["weights"] == h["weights"] and q["best"] == h["best"] and
                        (q["train"], q["val"]) == (r["train"], r["val"]), "探针主体与确认模型不符")
                probes.append(q)
        collect(tag, [[r[k] for r in rows] for k in ("train", "val")], [s["network"] for s in scores])
        if tag.startswith("IL"):
            check_center(group["fixed_v"], [x["fixed_v"] for x in probes])
            check_center(group["fixed_w"], [x["fixed_w"] for x in scores])
        if tag == "IO0":
            metrics = [r["activity"] for r in scores]
            for name in PROBES:
                aliases[name] = [k+"/"+name for k in keys]
                tab = report["groups"][name]
                require(tab["seeds"] == seeds, "探针编号数错误")
                collect(name, check_penalty(name, tab, probes), [s["ridge"][name] for s in scores])
    unique = {k for t, labels in aliases.items() if t not in PROBES for k in labels}
    require(len(order) == 1 and unique == set(joint["jobs"]) == set(read(fit/"confirm.json")["jobs"])
            and len(unique) == len(joint["jobs"]) == trained["count"] == seal["count"] == report["models"]
            and aliases == report["aliases"] and set(aliases) == set(report["groups"]), "别名或图序错误")
    return raw, numbers, metrics


def recount(root, report, draws=50000):
    matrices, counts, changes = from_files(root, report)
    return dict(**verify(report, matrices, counts, changes, draws), seal=report["seal"],
                models=report["models"], screen=72, archived_probes=24,
                io_probes=len(PROBES), bitmaps=report["models"]+len(PROBES)*report["n"])
