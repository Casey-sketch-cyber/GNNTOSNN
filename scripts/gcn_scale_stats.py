"""04m 仅用已封存的 JSON 复算。训练、评估入口不导入本模块。"""
import json
import sys
from pathlib import Path

import numpy as np

import gcn_scale_audit as audit
from direct_export import read
from gcn_scale import ARMS, LOCK, PRIOR, REPORT, SEAL, Scale
from gin_dose import CONFIRM
from gin_dose_stats import policy
from gin_mech_probe import unpack_bits
from gin_mech_stats import DRAWS, analytic, extrema, paired_cross, welch_outer
from gin_noise import require
from gin_noise_sources import lf

CANDIDATES = ("st0", "st10", "st20")
FIRST = (("st0", "a20"), ("st0", "s0"), ("st0", "st10"), ("st0", "st20"),
         ("st10", "a20"), ("st20", "a20"))
SECOND = tuple((x, y) for x in CANDIDATES for y in ("at20", "ai20", "ct20"))
DESCRIPTION = (("st10", "s10"), ("st0", "qt0"), ("st20", "st10"))
REFERENCES = {"a20": "a0", "at20": "a0", "ai20": "a0", "ct20": "c0",
              "s10": "s0", "st0": "s0", "st10": "s0", "st20": "s0", "qt0": "s0"}
TAILS = {"nominal": .025, "adjusted": .025/6}


def flags(values, radius):
    out = {}
    n = len(CONFIRM)
    for tag, ref in REFERENCES.items():
        diff = {p: int((values[ref][p]-values[tag][p]).sum()) for p in ("t", "v", "h")}
        causes = [p for p in ("v", "h") if diff[p] + (2*radius*n if p == "h" else 0) >= 50*n]
        if diff["t"] >= 2000*n and causes:
            out[tag] = causes
    return out


def contrast(pair, hits, impaired, sensitive, index, draws):
    a, b = pair
    weights = {a: 1, b: -1}
    counts = {k: hits[k].sum(1, dtype=np.int64) for k in pair}
    values = hits[a].astype(np.int16)-hits[b].astype(np.int16)
    delta = int(values.sum())/(50*len(CONFIRM))
    seed = 44001+index
    phase = "first" if index < 6 else "conjunction" if index < 15 else "descriptive"
    tails = TAILS if index < 15 else {"nominal": .025}
    w, _ = analytic(delta, {k: v/50 for k, v in counts.items()}, weights, tails)
    c = paired_cross(values, seed, draws, tails)
    result = dict(labels=list(pair), seed=seed, phase=phase, delta=delta, welch=w, crossed=c,
                  paired_delta=(values.sum(1)/50).tolist(), draws=draws)
    if phase != "descriptive":
        bounds = {k: (v-1, v+1) for k, v in counts.items()}
        points = extrema(bounds, weights)
        w1 = welch_outer(counts, bounds, weights, points, tails)
        c1 = [c["adjusted"][0]-.04, c["adjusted"][1]+.04]
        raw = policy([delta, delta], w["adjusted"], c["adjusted"], set(pair) & impaired.keys())
        robust = policy(points, w1, c1, set(pair) & sensitive.keys())
        result.update(raw=raw, sensitivity=dict(points=points, welch=w1, crossed=c1, verdict=robust),
                      verdict=robust if raw == robust else "未定")
    return result


def calculate(values, hits, draws=DRAWS):
    require(set(hits) == set(values) == set(PRIOR) | set(ARMS), "配方矩阵不全")
    for tag, matrix in hits.items():
        require(matrix.shape == (8, 5000) and np.isin(matrix, [0, 1]).all()
                and np.array_equal(matrix.sum(1), values[tag]["h"]), "位图对齐有误")
        for part, size in (("t", 40000), ("v", 5000), ("h", 5000)):
            v = values[tag][part]
            require(v.shape == (8,) and v.dtype.kind == "i" and 0 <= v.min() <= v.max() <= size,
                    "计数须为八个有符号整数")
    impaired, sensitive = flags(values, 0), flags(values, 1)
    tests = [contrast(pair, hits, impaired, sensitive, i, draws)
             for i, pair in enumerate(FIRST+SECOND+DESCRIPTION)]
    gates = {}
    for i, tag in enumerate(CANDIDATES):
        first = tests[(0, 4, 5)[i]]
        require(first["labels"] == [tag, "a20"], "首项错位")
        ok = first["verdict"] == "左侧领先"
        extra = tests[6+3*i:9+3*i]
        gates[tag] = dict(first=first["verdict"], second_open=ok, impaired=tag in sensitive,
                          all_four=ok and all(x["verdict"] == "左侧领先" for x in extra))
    no_drop = all(t["verdict"] == "左侧领先" for t in tests[2:4])
    return dict(impaired=impaired, impaired_sensitive=sensitive, tests=tests, gates=gates,
                zero_beats_both=no_drop)


def trajectory(row):
    history = row["history"]
    best = row["selected_epoch"]
    decayed = next((r["epoch"] for r in history if r["lr"] < history[0]["lr"]), None)
    return dict(key=row["key"], epochs=row["epochs"], best=best, decay=decayed,
                first_loss=[history[0][k] for k in ("train_loss", "val_loss")],
                best_loss=[history[best-1][k] for k in ("train_loss", "val_loss")])


def compute(root, commit, draws=DRAWS):
    seal = read(root/"seal.json")
    require(seal == audit.finish(root, commit) and seal["previous_seal"] == SEAL
            and not (root/"failed").exists(), "原始封存不符")
    groups = audit.prior_jobs()
    groups.update({tag: [Scale(recipe, seed) for seed in CONFIRM] for tag, recipe in ARMS.items()})
    require(len({job.key for group in groups.values() for job in group}) == 96, "误复用模型")
    values, hits, summaries = {}, {}, {}
    for tag, group in groups.items():
        require(tuple(j.seed for j in group) == CONFIRM, "训练编号次序变化")
        folder = audit.OLD if tag in PRIOR else root
        reloads = [read(folder/"reload"/(j.key+".json")) for j in group]
        held = [read(folder/"holdout"/(j.key+".json")) for j in group]
        traces = [trajectory(read(folder/"training"/(j.key+".json"))) for j in group]
        hits[tag] = np.stack([unpack_bits(r["bitmap"]) for r in held])
        values[tag] = dict(t=np.array([p["train"] for p in reloads], dtype=np.int64),
                           v=np.array([p["val"] for p in reloads], dtype=np.int64),
                           h=np.array([p["correct"] for p in held], dtype=np.int64))
        info = dict(traces=traces, p=group[0].percent, source="04j" if tag in PRIOR else "04m")
        for part, counts in values[tag].items():
            scale = 400 if part == "t" else 50
            info[part] = (counts/scale).tolist()
            info[part+"_mean"] = float(counts.mean()/scale)
        info["h_sd"] = float(counts.std(ddof=1)/50)
        summaries[tag] = info
    start = read(root/"origin.json")["start_ns"]
    return dict(commit=commit, plan=LOCK, previous_seal=SEAL, seal=lf(root/"seal.json"),
                frozen=lf(root/"frozen.json"), elapsed_seconds=(seal["done_ns"]-start)/1e9,
                seeds=list(CONFIRM), groups=summaries, tails=TAILS, count=seal["count"],
                **calculate(values, hits, draws))


def archived():
    approval = read(Path("tasks/04m-reviewed.json"))
    receipt = read(REPORT/"receipt.json")
    root = REPORT/"records"
    seal = read(root/"seal.json")
    require(receipt["commit"] == approval["commit"] == seal["commit"]
            and approval["plan_commit"] == LOCK and lf(root/"seal.json") == receipt["seal"]
            and lf(root/"frozen.json") == receipt["frozen"] and receipt["exit"] == 0
            and {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
            == set(seal["files"]) | {"seal.json"}, "报告、审批或封存文件集不符")
    return compute(root, receipt["commit"])


if __name__ == "__main__":
    require(len(sys.argv) == 1, "只读本项目已归档的 04m")
    print(json.dumps(archived(), indent=2, ensure_ascii=False, allow_nan=False, sort_keys=True))
