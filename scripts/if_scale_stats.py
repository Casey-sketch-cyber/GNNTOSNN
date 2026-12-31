"""04n 动手前登记的三个主检、两个合取路径和全部描述项。只读已封存的 JSON。"""
import json
import sys
from pathlib import Path

import numpy as np

import if_scale_audit as audit
from direct_export import read
from gin_dose_stats import policy
from gin_mech_probe import unpack_bits
from gin_mech_stats import DRAWS, analytic, extrema, paired_cross, welch_outer
from gin_noise import require
from gin_noise_sources import lf
from if_scale_model import LOCK, PLAN_SHA, PROBE_RESULT, REPORT, SEEDS, TAGS, Run

TAILS = {"nominal": .025, "adjusted": .025/3}
TARGETS = ("gcn-X2", "gcn-X8")
BASES = ("gcn-P", "gcn-P2", "gcn-P8")
SIZES = {"f": 35000, "v": 5000, "u": 5000}
N = len(SEEDS)


def pair(a, b):
    return {a: 1, b: -1}


def contrasts(with_g):
    """此顺序也固定了逐项重抽的种子。四项交互不拆成两次独立重抽。"""
    specs = [{"gin-B": 1, "gin-A": -1, "gcn-B": -1, "gcn-A": 1}]
    specs.extend(pair(k, "gcn-A") for k in TARGETS)
    specs.extend(pair(k, base) for k in TARGETS for base in BASES)
    for prefix in ("gcn-", "gin-"):
        a, i, r, b = (prefix+arm for arm in "AIRB")
        specs.extend((pair(b, a), pair(i, a), pair(r, a), pair(b, i), pair(b, r),
                      {b: 1, i: -1, r: -1, a: 1}))
    specs.extend(pair("gcn-"+arm, "gcn-P") for arm in "AIRB")
    specs.extend(pair(k, "gcn-C") for k in ("gcn-A", *TARGETS))
    specs.extend(pair(k, "gcn-P") for k in BASES[1:])
    if with_g:
        specs.extend(pair("gcn-G", k) for k in ("gcn-A", "gcn-P"))
    return specs


def flags(values, radius):
    """三万五千张 F 的五点为 1,750 张。V 选轮集不作 ±1 扰动。"""
    out = {}
    for tag in values:
        family, arm = tag.split("-")
        if arm in ("C", "P", "A"):
            continue
        ref = family + ("-P" if arm.startswith("P") else "-A")
        drop = {p: int((values[ref][p]-values[tag][p]).sum()) for p in SIZES}
        causes = [p for p in ("v", "u") if drop[p]+(2*radius*N if p == "u" else 0) >= 50*N]
        if drop["f"] >= 1750*N and causes:
            out[tag] = causes
    return out


def contrast(weights, hits, impaired, sensitive, index, draws):
    phase = "primary" if index < 3 else "conjunction" if index < 9 else "descriptive"
    formal = index < 9
    counts = {k: hits[k].sum(1, dtype=np.int64) for k in weights}
    values = sum(w*hits[k].astype(np.int16) for k, w in weights.items())
    delta = int(values.sum())/(50*N)
    seed = 46001+index
    tails = TAILS if formal else {"nominal": .025}
    w, _ = analytic(delta, {k: v/50 for k, v in counts.items()}, weights, tails)
    c = paired_cross(values, seed, draws, tails)
    bounds = {k: (v-1, v+1) for k, v in counts.items()}
    points = extrema(bounds, weights)
    level = "adjusted" if formal else "nominal"
    outer = welch_outer(counts, bounds, weights, points, {"adjusted": tails[level]})
    margin = sum(abs(x) for x in weights.values())*.02
    wider = [c[level][0]-margin, c[level][1]+margin]
    safe = dict(points=points, welch=outer, crossed=wider, level=level)
    result = dict(weights=weights, seed=seed, phase=phase, delta=delta,
                  paired_delta=(values.sum(1)/50).tolist(), welch=w, crossed=c,
                  draws=draws, sensitivity=safe, sensitive_exploration="gcn-X8" in weights)
    if formal:
        raw = policy([delta, delta], w[level], c[level], weights.keys() & impaired.keys())
        robust = policy(points, outer, wider, weights.keys() & sensitive.keys())
        safe.update(verdict=robust)
        result.update(raw=raw, verdict=robust if raw == robust else "未定")
    return result


def calculate(values, hits, with_g, draws=DRAWS):
    tags = TAGS if with_g else TAGS[:-1]
    require(type(with_g) is bool and set(hits) == set(values) == set(tags), "配方矩阵不全")
    for tag, matrix in hits.items():
        require(matrix.shape == (N, 5000) and np.isin(matrix, [0, 1]).all()
                and np.array_equal(matrix.sum(1), values[tag]["u"]), "U 位图对齐有误")
        for part, size in SIZES.items():
            v = values[tag][part]
            require(v.shape == (N,) and v.dtype.kind == "i" and 0 <= v.min() <= v.max() <= size,
                    "计数须为八个有符号整数")
    impaired, sensitive = flags(values, 0), flags(values, 1)
    tests = [contrast(w, hits, impaired, sensitive, i, draws)
             for i, w in enumerate(contrasts(with_g))]
    gates = {}
    for i, tag in enumerate(TARGETS):
        first = tests[i+1]
        extra = tests[3+3*i:6+3*i]
        require(first["weights"] == pair(tag, "gcn-A")
                and [t["weights"] for t in extra] == [pair(tag, base) for base in BASES],
                "合取顺序变化")
        ok = first["verdict"] == "左侧领先"
        for item in extra:
            item["open"] = ok
        gates[tag] = dict(first=first["verdict"], second_open=ok, impaired=tag in sensitive,
                          all_three=ok and all(x["verdict"] == "左侧领先" for x in extra))
    return dict(impaired=impaired, impaired_sensitive=sensitive, tests=tests, gates=gates)


def trajectory(row):
    history = row["history"]
    best = row["selected_epoch"]
    decayed = next((h["epoch"] for h in history if h["lr"] < history[0]["lr"]), None)
    return dict(key=row["key"], epochs=row["epochs"], best=best, decay=decayed,
                first_loss=[history[0][k] for k in ("train_loss", "val_loss")],
                best_loss=[history[best-1][k] for k in ("train_loss", "val_loss")])


def compute(root, commit, draws=DRAWS):
    seal = read(root/"seal.json")
    require(not (root/"failed").exists() and not any((root/f"pause{i}").exists() for i in (0, 1))
            and seal == audit.finish(root, commit), "训练异常或原始封存不符")
    reg = audit.registration(root, commit)
    tags = TAGS if reg["with_g"] else TAGS[:-1]
    require(seal["count"] == len(tags)*N, "组数不符")
    values, hits, summaries = {}, {}, {}
    for tag in tags:
        keys = [Run(tag, seed).key+".json" for seed in SEEDS]
        reloads = [read(root/"reload"/k) for k in keys]
        held = [read(root/"holdout"/k) for k in keys]
        traces = [trajectory(read(root/"training"/k)) for k in keys]
        hits[tag] = np.stack([unpack_bits(h["bitmap"]) for h in held])
        values[tag] = dict(f=np.array([p["train"] for p in reloads], dtype=np.int64),
                           v=np.array([p["val"] for p in reloads], dtype=np.int64),
                           u=np.array([p["correct"] for p in held], dtype=np.int64))
        info = dict(traces=traces, p=Run(tag, SEEDS[0]).percent, recipe=reg["recipes"][tag])
        for part, counts in values[tag].items():
            scale = SIZES[part]//100
            info[part] = (counts/scale).tolist()
            info[part+"_mean"] = float(counts.mean()/scale)
        info["u_sd"] = float(values[tag]["u"].std(ddof=1)/50)
        summaries[tag] = info
    frozen = read(root/"frozen.json")
    return dict(commit=commit, plan=LOCK, plan_sha256=PLAN_SHA, probe=PROBE_RESULT,
                seal=lf(root/"seal.json"), frozen=lf(root/"frozen.json"),
                train_to_freeze_seconds=(frozen["frozen_ns"]-reg["start_ns"])/1e9,
                release_seconds=(seal["done_ns"]-read(root/"release.json")["start_ns"])/1e9,
                seeds=list(SEEDS), groups=summaries, tails=TAILS, count=seal["count"],
                with_g=reg["with_g"], **calculate(values, hits, reg["with_g"], draws))


def archived():
    approval = read(Path("tasks/04n-training-reviewed.json"))
    receipt = read(REPORT/"receipt.json")
    root = REPORT/"records"
    seal = read(root/"seal.json")
    require(receipt["commit"] == approval["commit"] == seal["commit"]
            and approval["plan_commit"] == LOCK and approval["plan_sha256"] == PLAN_SHA
            and lf(root/"seal.json") == receipt["seal"]
            and lf(root/"frozen.json") == receipt["frozen"] and receipt["exit"] == 0
            and {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
            == set(seal["files"]) | {"seal.json"}, "报告、审批或封存文件集不符")
    return compute(root, receipt["commit"])


if __name__ == "__main__":
    require(len(sys.argv) == 1, "只读本项目已归档的 04n")
    print(json.dumps(archived(), indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True))
