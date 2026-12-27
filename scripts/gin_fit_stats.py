"""04k 双重封存后的离线计算。对照一律先按 911–918 和同一图顺序对齐。"""
from pathlib import Path

import numpy as np

import gin_dose_audit as earlier
import gin_fit_audit as audit
from direct_export import read
from gin_dose import CONFIRM, LOCK as J_LOCK, panel
from gin_dose_stats import analyze
from gin_fit import ARMS, J_REPORT, LOCK, PREVIOUS, PRIOR, REPORT, Fit
from gin_mech_probe import unpack_bits
from gin_mech_stats import DRAWS
from gin_noise import require
from gin_noise_sources import lf

CANDIDATES = ("st0", "st20", "gt20")
EXTRA = ("at30", "ai30", "ct30")
REFERENCES = {"a30": "a0", "at30": "a0", "ai30": "a0", "ct30": "c0", "s20": "s0",
              "st0": "s0", "st20": "s0", "gt20": "s0", "qt20": "s0"}
FIRST = tuple((x, "a30") for x in CANDIDATES)
SECOND = tuple((x, y) for x in CANDIDATES for y in EXTRA)
DESCRIPTIVE = (("gt20", "st20"), ("st20", "s20"), ("st20", "st0"),
               ("st0", "s0"), ("st20", "qt20"), ("gt20", "qt20"))


def impaired(values, radius):
    out = {}
    for name, base in REFERENCES.items():
        diffs = {k: int((values[base][k]-values[name][k]).sum()) for k in ("t", "v", "h")}
        n = len(CONFIRM)
        if diffs["t"] >= 2000*n:
            causes = []
            if diffs["v"] >= 50*n:
                causes.append("V")
            if diffs["h"]+2*radius*n >= 50*n:
                causes.append("H")
            if causes:
                out[name] = causes
    return out


def gates(tests):
    require(tuple(tuple(t["labels"]) for t in tests) == FIRST+SECOND+DESCRIPTIVE, "检验顺序变化")
    out = {}
    for i, tag in enumerate(CANDIDATES):
        first = tests[i]["verdict"]
        extra = tests[3+3*i:6+3*i]
        passed = first == "左侧领先"
        out[tag] = dict(first=first, second_open=passed,
                        all_four=passed and all(t["verdict"] == "左侧领先" for t in extra))
    return out


def calculate(groups, values, hits, draws=DRAWS):
    require(set(values) == set(hits) == set(groups) == set(PRIOR) | set(ARMS),
            "配方矩阵不全")
    require(len({j for keys in groups.values() for j in keys}) == 12*len(CONFIRM), "误复用训练")
    for k, bits in hits.items():
        require(bits.shape == (len(CONFIRM), 5000) and np.isin(bits, [0, 1]).all()
                and np.array_equal(bits.sum(1), values[k]["h"]), "位图未对齐")
    flags = impaired(values, 0)
    sensitive = impaired(values, 1)
    tests = []
    for i, pair in enumerate(FIRST+SECOND+DESCRIPTIVE):
        phase = "first" if i < 3 else "conjunction" if i < 12 else "descriptive"
        seed = 41004 if i == 0 else 42001+i
        # 复用 04j 的三项校正及数值保护。fixed 选择该口径，方向取决于显式传入的 pair。
        r = analyze("fixed" if i < 12 else "component", pair, seed, groups, hits,
                    flags, sensitive, draws=draws)
        r.update(key="-".join(pair), phase=phase)
        tests.append(r)
    # 与 04j 次要项使用同一随机流，反向分差和名义区间都须吻合。
    ref = analyze("temp", ("a30", "st0"), 41004, groups, hits, flags, sensitive, draws=draws)
    require(ref["delta"] == -tests[0]["delta"] and all(np.allclose(
        ref[method]["nominal"], -np.array(tests[0][method]["nominal"])[::-1], atol=1e-10, rtol=0)
        for method in ("welch", "crossed")), "04j 反向对照未重现")
    return dict(impaired=flags, impaired_sensitive=sensitive, tests=tests, gates=gates(tests))


def sealed(root, approval, lock):
    records = root/"records"
    receipt, reviewed = read(root/"receipt.json"), read(approval)
    require(reviewed["plan_commit"] == lock and reviewed["commit"] == receipt["commit"]
            and receipt["exit"] == 0 and lf(records/"seal.json") == receipt["seal"]
            and lf(records/"frozen.json") == receipt["frozen"], "审批或回执不符")
    seal = read(records/"seal.json")
    require(seal["commit"] == receipt["commit"] and {p.relative_to(records).as_posix()
            for p in records.rglob("*") if p.is_file()} == set(seal["files"]) | {"seal.json"}
            and all(lf(records/name) == h for name, h in seal["files"].items()),
            "封存目录有遗漏、增项或内容变化")
    return records, receipt, seal


def compute(root=REPORT, old_root=J_REPORT, reviewed=Path("tasks/04k-recovery-reviewed.json"),
            j_reviewed=Path("tasks/04j-reviewed.json"), *, draws=DRAWS):
    records, receipt, seal = sealed(root, reviewed, LOCK)
    old, j_receipt, j_seal = sealed(old_root, j_reviewed, J_LOCK)
    require(j_receipt["commit"] == PREVIOUS and seal["previous_seal"] == j_receipt["seal"]
            and receipt["previous_seal"] == j_receipt["seal"], "前后两批封存不相符")
    require(seal == audit.finish(records, receipt["commit"])
            and j_seal == earlier.finish(old, PREVIOUS), "无法复算两批封存清单")
    audit.compare_origins(records, old)
    selected = panel(read(old/"panel.json")["chosen"])
    groups = {tag: [j.key for j in selected[name]] for tag, name in PRIOR.items()}
    groups.update({tag: [Fit(r, seed).key for seed in CONFIRM] for tag, r in ARMS.items()})
    values, hits, summary = {}, {}, {}
    for tag, names in groups.items():
        folder = old if tag in PRIOR else records
        checks = [read(folder/"reload"/(key+".json")) for key in names]
        measured = [read(folder/"holdout"/(key+".json")) for key in names]
        hits[tag] = np.stack([unpack_bits(row["bitmap"]) for row in measured])
        values[tag] = dict(t=np.array([r["train"] for r in checks], dtype=np.int64),
                           v=np.array([r["val"] for r in checks], dtype=np.int64),
                           h=np.array([r["correct"] for r in measured], dtype=np.int64))
        info = dict(keys=names, source="04j" if tag in PRIOR else "04k")
        for field, vals in values[tag].items():
            divisor = 400 if field == "t" else 50
            info[field] = (vals/divisor).tolist()
            info[field+"_mean"] = float(vals.mean()/divisor)
        info["h_sd"] = float(values[tag]["h"].std(ddof=1)/50)
        summary[tag] = info
    start = read(records/"origin.json")["start_ns"]
    return dict(commit=receipt["commit"], plan=LOCK, previous=PREVIOUS, seal=receipt["seal"],
                frozen=receipt["frozen"], previous_seal=j_receipt["seal"], seeds=list(CONFIRM),
                groups=summary, count=seal["count"], elapsed_seconds=(seal["done_ns"]-start)/1e9,
                **calculate(groups, values, hits, draws))
