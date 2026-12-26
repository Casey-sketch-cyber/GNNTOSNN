"""04j 统计。只在核对全体封存回执后读取 H 位图。"""
import json
from pathlib import Path

import numpy as np

import gin_dose_audit as audit
from direct_export import read
from gin_dose import (CONFIRM, FAMILIES, LOCK, PCTS, REPORT, SEARCH, base_jobs, curve, panel)
from gin_mech_probe import unpack_bits
from gin_mech_stats import DRAWS, analytic, extrema, paired_cross, welch_outer
from gin_noise import require
from gin_noise_sources import lf

MAIN = (
    ("fixed", ("gin-Ap", "gin-S0")),
    ("tuned", ("gin-Sp", "gin-Ap")),
    ("grid", ("gin-Sp", "gin-grid")),
)
SECONDARY = (
    ("temp", ("gin-Ap", "gin-temp")),
    ("gin-base", ("gin-S0", "gin-A0")),
    ("gin-common", ("gin-S0", "gin-C0")),
    ("gcn-base", ("gcn-S0", "gcn-A0")),
    ("gcn-common", ("gcn-S0", "gcn-C0")),
    ("gcn-tuned", ("gcn-Sp", "gcn-Ap")),
    ("interaction-common", ("gin-S0", "gin-C0", "gcn-S0", "gcn-C0")),
    ("interaction-tuned", ("gin-Sp", "gin-Ap", "gcn-Sp", "gcn-Ap")),
    ("gin-a-gain", ("gin-Ap", "gin-A0")),
    ("gin-s-gain", ("gin-Sp", "gin-S0")),
    ("gcn-a-gain", ("gcn-Ap", "gcn-A0")),
    ("gcn-s-gain", ("gcn-Sp", "gcn-S0")),
)
TAILS = {"nominal": .025, "adjusted": .025/len(MAIN)}
REFERENCES = {"Ap": "A0", "Sp": "S0", "grid": "S0", "temp": "S0"}


def impaired(t, v, h, radius):
    """数组单位均为整数张。T 与已精确重载的 V 固定，H 每份正负 radius 张。"""
    flags = {}
    for key in h:
        family, label = key.split("-")
        if label not in REFERENCES:
            continue
        base = family+"-"+REFERENCES[label]
        n = len(h[key])
        if int((t[base]-t[key]).sum()) < 2000*n:
            continue
        triggers = []
        if int((v[base]-v[key]).sum()) >= 50*n:
            triggers.append("V")
        if int((h[base]-h[key]).sum()) + 2*n*radius >= 50*n:
            triggers.append("H")
        if triggers:
            flags[key] = triggers
    return flags


def policy(points, w, c, flagged):
    if not flagged:
        if points[0] >= 1 and min(w[0], c[0]) > 0:
            return "左侧领先"
        if points[1] <= -1 and max(w[1], c[1]) < 0:
            return "右侧领先"
        if min(w[0], c[0]) > -1 and max(w[1], c[1]) < 1:
            return "实用相当"
    return "未定"


def analyze(key, labels, seed, groups, hits, flags, robust, draws=DRAWS):
    primary = key in {p[0] for p in MAIN}
    require(all(name in hits for name in labels), "缺少对比记录")
    # 先按物理训练编号消去完全相同的项，避免零差仍计算出不为零的 Welch 区间。
    aliases, weights = {}, {}
    for label, sign in zip(labels, (1, -1, -1, 1)[:len(labels)], strict=True):
        rep = aliases.setdefault(tuple(groups[label]), label)
        weights[rep] = weights.get(rep, 0)+sign
    weights = {k: w for k, w in weights.items() if w}
    meta = dict(key=key, labels=list(labels), seed=seed, primary=primary, coefficients=weights)
    if not weights:
        require(not primary, "主项不应完全相同")
        return dict(**meta, shared=True, delta=0., welch={"nominal": [0., 0.]},
                    crossed={"nominal": [0., 0.]})
    counts = {k: hits[k].sum(1, dtype=np.int64) for k in weights}
    n, m = hits[labels[0]].shape
    require((n, m) == (len(CONFIRM), 5000), "确认位图大小不符")
    delta = sum(w*int(counts[k].sum()) for k, w in weights.items())/(50*n)
    scores = {k: v/50 for k, v in counts.items()}
    contrast = sum(w*hits[k].astype(np.int16) for k, w in weights.items())
    tails = TAILS if primary else {"nominal": .025}
    w, _ = analytic(delta, scores, weights, tails)
    c = paired_cross(contrast, seed, draws, tails)
    result = dict(**meta, delta=delta, welch=w, crossed=c, shared=False,
                  paired_delta=(contrast.sum(1)/50).tolist(), draws=draws)
    if primary:
        limits = {k: (v-1, v+1) for k, v in counts.items()}
        endpoints = extrema(limits, weights)
        w1 = welch_outer(counts, limits, weights, endpoints, TAILS)
        pad = sum(abs(x) for x in weights.values())/50
        c1 = [c["adjusted"][0]-pad, c["adjusted"][1]+pad]
        unprotected = policy([delta, delta], w["adjusted"], c["adjusted"], set(labels) & flags.keys())
        protected = policy(endpoints, w1, c1, set(labels) & robust.keys())
        result.update(raw=unprotected, sensitivity=dict(points=endpoints, welch=w1, crossed=c1,
                                                        verdict=protected),
                      verdict=protected if unprotected == protected else "未定")
    return result


def compute(root=REPORT, reviewed=Path("tasks/04j-reviewed.json")):
    records, approval = root/"records", read(reviewed)
    receipt = read(root/"receipt.json")
    commit = receipt["commit"]
    require(commit == approval["commit"] and approval["plan_commit"] == LOCK
            and lf(records/"seal.json") == receipt["seal"]
            and lf(records/"frozen.json") == receipt["frozen"], "审批或封存指纹不符")
    seal = audit.finish(records, commit)
    require(read(records/"seal.json") == seal and
            {p.relative_to(records).as_posix() for p in records.rglob("*") if p.is_file()}
            == set(seal["files"]) | {"seal.json"}, "落盘清单不一致")
    screen = read(records/"panel.json")
    chosen, groups = screen["chosen"], screen["groups"]
    h, v, t, hits, scores = {}, {}, {}, {}, {}
    for label, jobs in panel(chosen).items():
        probes = [read(records/"reload"/(j.key+".json")) for j in jobs]
        rows = [read(records/"holdout"/(j.key+".json")) for j in jobs]
        hits[label] = np.stack([unpack_bits(r["bitmap"]) for r in rows])
        h[label] = np.asarray([r["correct"] for r in rows], dtype=np.int64)
        v[label] = np.asarray([r["val"] for r in probes], dtype=np.int64)
        t[label] = np.asarray([r["train"] for r in probes], dtype=np.int64)
        scores[label] = dict(p=jobs[0].percent, h=(h[label]/50).tolist(), v=(v[label]/50).tolist(),
                             t=(t[label]/400).tolist(), h_mean=float(h[label].mean()/50),
                             h_sd=float(h[label].std(ddof=1)/50), v_mean=float(v[label].mean()/50),
                             t_mean=float(t[label].mean()/400), keys=groups[label])
    flags, robust = (impaired(t, v, h, r) for r in (0, 1))
    results = []
    for i, (key, terms) in enumerate(MAIN+SECONDARY):
        if key == "temp" and not chosen["include_temp"]:
            results.append(dict(key=key, missing="合成预算未纳入"))
        else:
            results.append(analyze(key, terms, 41001+i, groups, hits, flags, robust))
    curves = {}
    for arch in FAMILIES:
        for side in ("a", "s"):
            grid = curve(arch, side, chosen["gcn"])
            curves[arch+"-"+side] = [
                dict(p=p, counts=[screen["scores"][j.key] for j in grid if j.percent == p])
                for p in PCTS]
    reg = read(records/"registration.json")
    return dict(commit=commit, seal=receipt["seal"], frozen=receipt["frozen"], chosen=chosen,
                count=seal["count"], unique_confirm=seal["holdout_count"], groups=scores,
                screen=curves, search_seeds=list(SEARCH), confirm_seeds=list(CONFIRM),
                gcn_base={j.key: screen["scores"][j.key] for j in base_jobs()},
                impaired=flags, impaired_sensitive=robust, tests=results,
                elapsed_seconds=(seal["done_ns"]-reg["start_ns"])/1e9)


if __name__ == "__main__":
    print(json.dumps(compute(), ensure_ascii=False, indent=2, allow_nan=False, sort_keys=True))
