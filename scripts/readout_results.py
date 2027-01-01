"""04o 从封存的匿名 JSON 复算，不打开图、模型、特征缓存或以前的留出集。"""
import json
from pathlib import Path
import sys

import numpy as np

from direct_export import read
from gin_mech_probe import unpack_bits
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash
from readout_model import (DEV, LARGE, LOCK, PLANS, SEARCH, SMALL, Run, grid, panel)
from readout_probe import TRAIN, historic
from readout_ridge import GRID, LINEAR, NEIGHBOR
from readout_seal import verified
from readout_stats import DRAWS, SIZES, calculate

REPORT = Path("results/gcn-readout")


def summarize(counts):
    require(0 < len(counts) <= len(SIZES), "分段数量错误")
    result = {}
    for part, numbers in counts.items():
        array = np.asarray(numbers, dtype=np.int64)
        size = SIZES[part]
        require(len(array) > 1 and 0 <= array.min() <= array.max() <= size, "汇总数量错误")
        result[part] = dict(count=array.tolist(), mean=float(array.mean()/(size/100)),
                            sd=float(array.std(ddof=1)/(size/100)))
    result["train_val_gap"] = result["r"]["mean"]-result["v"]["mean"]
    if "w" in counts:
        result["train_w_gap"] = result["r"]["mean"]-result["w"]["mean"]
        result["first8"] = {part: float(np.mean(numbers[:8])/(SIZES[part]/100))
                            for part, numbers in counts.items()}
    return result


def grid_results(fit, selected):
    table = {}
    for name in SEARCH:
        best = selected["chosen"][name]
        scores = []
        for p, d in grid(name):
            jobs = [Run(name, p, d, seed) for seed in DEV]
            base = [read(fit/"reload"/(j.key+".json")) for j in jobs]
            train = [r["train"] for r in base]
            val = [r["val"] for r in base]
            require(val == [selected["counts"][j.key] for j in jobs], "筛选计数不符")
            scores.append(dict(percent=p, l2_index=d, win=[p, d] == best,
                               **summarize(dict(r=train, v=val))))
        cap = max(d for _, d in grid(name))
        table[name] = dict(selected=best, grid=scores, max_l2_index=cap,
                           percent_boundary=best[0] in (0, 20), l2_boundary=best[1] in (0, cap))
    return table


def changes(rows):
    fields = ("before", "after", "gain", "loss", "changed")
    out = {k: [v[k] for v in rows] for k in fields}
    out["mean"] = {k: float(np.mean(out[k])/50) for k in fields}
    out["after_minus_before"] = float(np.mean(np.subtract(out["after"], out["before"]))/50)
    return out


def penalties(rows):
    values = [r["selected"] for r in rows]
    return dict(grid=list(GRID), selected=values, low=values.count(min(GRID)),
                high=values.count(max(GRID)), features=rows[0]["features"],
                used=[r["used"] for r in rows], inner_correct=[r["correct"] for r in rows])


def development_summary(rows):
    return summarize(dict(r=[r["train"] for r in rows], v=[r["val"] for r in rows]))


def past(probe):
    summary = {}
    for arm in ("A", "P", "C"):
        jobs = [j for j in historic() if j.arm == arm]
        items = [read(probe/"reports"/(j.key+".json")) for j in jobs]
        item = dict(seeds=[j.seed for j in jobs], original=development_summary(items),
                    fixed_v=changes([r["fixed_v"] for r in items]), ridge={}, refit={})
        for k in LINEAR:
            rows = [r["ridge"][k] for r in items]
            item["ridge"][k] = dict(**development_summary(rows), penalty=penalties(rows))
        for k in items[0]["refit"]:
            rows = [r["refit"][k] for r in items]
            item["refit"][k] = dict(**development_summary(rows), parameters=rows[0]["parameters"],
                                     epochs=rows[0]["epochs"])
        summary[arm] = item
    return summary


def group_arrays(train, val, held):
    matrix = np.stack([unpack_bits(r["bitmap"]) for r in held])
    counts = dict(r=np.array(train, dtype=np.int64), v=np.array(val, dtype=np.int64),
                  w=np.array([h["correct"] for h in held], dtype=np.int64))
    return matrix, counts, summarize(counts)


def group_data(fit, probe, evaluation, selected, extra):
    groups, hits, counts, detail = {}, {}, {}, {}
    models = panel(selected["chosen"], extra)
    require({k: [j.key for j in v] for k, v in models.items()} == selected["aliases"],
            "确认组别名改变")
    for k, jobs in models.items():
        groups[k] = [j.key for j in jobs]
        net = [read(fit/"training"/(j.key+".json")) for j in jobs]
        scores = [read(evaluation/"scores"/(j.key+".json"))["result"] for j in jobs]
        data = [read(fit/"reload"/(j.key+".json")) for j in jobs]
        hits[k], counts[k], item = group_arrays([r["train"] for r in data],
            [r["val"] for r in data], [r["network"] for r in scores])
        j = jobs[0]
        item.update(parameters=net[0]["parameters"], percent=j.percent, l2_index=j.l2,
                    best=[r["selected_epoch"] for r in net], epochs=[r["epochs"] for r in net],
                    seeds=[job.seed for job in jobs])
        require(len({r["parameters"] for r in net}) == 1, "同一结构参数量变化")
        if j.tag == "IL":
            item.update(fixed_w=changes([r["fixed_w"] for r in scores]),
                        fixed_v=changes([read(probe/"reports"/(job.key+".json"))["fixed_v"]
                                         for job in jobs]))
        if k.endswith("*"):
            item["alias"] = k[:2]+"0" if not j.percent and not j.l2 else None
        detail[k] = item

    jobs = models["IO0"]
    reports = [read(probe/"reports"/(j.key+".json")) for j in jobs]
    results = [read(evaluation/"scores"/(j.key+".json"))["result"] for j in jobs]
    for k in LINEAR+NEIGHBOR:
        groups[k] = [j.key+"/"+k for j in jobs]
        rows = [r["ridge"][k] for r in reports]
        hits[k], counts[k], item = group_arrays([r["train"] for r in rows],
            [r["val"] for r in rows], [r["ridge"][k] for r in results])
        item.update(seeds=[j.seed for j in jobs], penalty=penalties(rows))
        detail[k] = item
    return groups, counts, hits, detail, [r["activity"] for r in results]


def compute(root, draws=DRAWS):
    fit, probe, evaluation = (root/n for n in ("fit", "probes", "evaluation"))
    commit = read(evaluation/"joint.json")["commit"]
    seal = verified(fit, probe, evaluation, commit)
    selected = read(fit/"selected.json")
    frozen = read(fit/"frozen.json")
    extra = frozen["extra"]
    groups, counts, hits, detail, measured = group_data(fit, probe, evaluation, selected, extra)
    require(len(groups["IO0"]) == len(LARGE if extra else SMALL), "确认编号数与预检不一致")
    return dict(plan=LOCK, plans=PLANS, train=TRAIN, probe=read(probe/"frozen.json")["commit"],
                commit=commit, seal=lf(evaluation/"seal.json"), models=seal["count"],
                inputs=content_hash(read(fit/"data.json")), screen=grid_results(fit, selected),
                old=past(probe), groups=detail, aliases=groups,
                **calculate(groups, counts, hits, measured, draws))


def records(root):
    """严格白名单。服务器上的模型、缓存、内部数据和日志不能进入公开归档。"""
    names = {}
    for folder, seal, extras in (("fit", "frozen.json", ["release.json"]),
                                  ("probes", "frozen.json", []),
                                  ("evaluation", "seal.json", [])):
        base = root/folder
        meta = read(base/seal)
        entries = {**meta["files"], **{f: lf(base/f) for f in [seal]+extras}}
        for key, value in entries.items():
            rel = Path(key)
            require(rel.suffix == ".json" and not rel.is_absolute() and ".." not in rel.parts
                    and (base/key).resolve(strict=True) == base.resolve()/rel and lf(base/key) == value,
                    "归档路径或摘要异常")
            names[folder+"/"+key] = value
    require(names["fit/release.json"] == read(root/"evaluation/seal.json")["release"],
            "联合封存未绑定留出放行")
    return names


def archived():
    root = REPORT/"records"
    known = read(REPORT/"receipt.json")
    inventory = records(root)
    require(known["records"] == len(inventory) and known["manifest"] == content_hash(inventory)
            and known["seal"] == inventory["evaluation/seal.json"]
            and {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
            == set(inventory), "归档与摘要清单不符")
    return compute(root)


if __name__ == "__main__":
    require(len(sys.argv) == 1, "从固定仓库归档复算")
    print(json.dumps(archived(), sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False))
