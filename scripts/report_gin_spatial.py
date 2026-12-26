"""04i · 封存后逐份检查，独立于服务器前向的统计和预先锁定的方向判断。"""
import json
import math
import re
from pathlib import Path
from statistics import fmean, variance

import numpy as np

from collect_gin_spatial import LIMIT, reproduce
from direct_export import read
from gin_noise import require
from gin_noise_sources import F, G, NODES, lf
from gin_spatial import locations
from gin_spatial_sources import LOCK, ORDER16, REPORT, evidence

PAIRS = (("gin", "reverse", "a"), ("gin", "s", "common"), ("gin", "ad10", "a"),
         ("gin", "s", "grid"), ("plus", "snorm", "s"), ("plus", "a", "anorm"),
         ("plus", "a", "snorm"))
EXTRA = (("plus", "a", "s"), ("plus", "a", "scale"))


def mean(values):
    return None if None in values else fmean(values)


def sample(row, n, width):
    a, r, w, b = (np.asarray(row[k]) for k in ("active", "r", "w", "b"))
    require(all(x.shape == (width,) and np.isfinite(x).all() and x.min() >= 0
                for x in (a, r, w, b)) and a.dtype.kind == "i" and a.max() <= n
            and np.all(r[a == 0] == 0) and np.all(a[w == 0] == 0), "通道统计无效")
    p, valid = row["positive"], row["valid"]
    require(isinstance(valid, int) and a.max() <= valid <= min(n, a.sum())
            and ((valid < n and p is None) or
                 (valid == n and math.isfinite(p) and p >= r.mean()-1e-12)), "R⁺ 缺失标识错误")
    ok = (w+b) > 0
    return dict(r=float(r.mean()), positive=p, coverage=float(a.mean()/n),
                w=float(w.mean()), b=float(b.mean()), missing=n-valid,
                share=float(np.mean(w[ok]/(w+b)[ok])) if ok.any() else None,
                undefined=int((~ok).sum()))


def summarize(site, steps, width, graphs=512, nodes=NODES):
    require(site["graphs"] == graphs and site["nodes"] == nodes and site["edges"] >= graphs
            and site["width"] == width and len(site["rows"]) == steps+1, "观测规模不符")
    rows = [sample(r, graphs, width) for r in site["rows"]]
    steps_only = rows[1:] or rows
    return dict(main=rows[0], step={k: mean([x[k] for x in steps_only]) for k in rows[0]})


def contrast(data, family, left, right):
    seeds = list(range(801, 807 if family == "gin" else 806))
    arms = [[data[family, name, s] for s in seeds] for name in (left, right)]
    site = locations(family)[-3]

    def values(group, view="main", field="r", diff=False):
        return [t[site][view][field] - (t["embed"][view][field] if diff else 0)
                if t[site][view][field] is not None else None for t in group]

    def delta(x, y):
        return [None if a is None or b is None else a-b for a, b in zip(x, y, strict=True)]

    a, b = [values(group) for group in arms]
    main = delta(a, b)
    sd = math.sqrt((variance(a)+variance(b))/2)
    step = delta(*(values(group, "step") for group in arms))
    pos = delta(*(values(group, field="positive") for group in arms))
    start = delta(*(values(group, diff=True) for group in arms))
    complete = all(t[site]["main"]["w"] > 0 and t[site]["main"]["positive"] is not None
                   and t["embed"]["main"]["positive"] is not None for group in arms for t in group)
    wins = sum(d > 0 for d in main)
    passes = (complete and fmean(main) > 0 and fmean(main) >= sd and wins >= 5
              and fmean(step) > 0 and fmean(pos) > 0 and fmean(start) > 0)
    reverse = all(d < 0 for d in main+step)
    return dict(family=family, left=left, right=right, site=site, seeds=seeds,
                left_values=a, right_values=b, delta=main, step_delta=step,
                positive_delta=pos, gain_delta=start, mean=fmean(main), step=fmean(step),
                positive=mean(pos), gain=fmean(start), pooled_sd=sd, wins=wins,
                complete=complete, passes=passes, reverse=reverse)


def decide(data):
    primary = [contrast(data, *k) for k in PAIRS]
    status = ("否决统一预测" if any(x["reverse"] for x in primary) else
              "统一预测暂未被推翻" if all(x["passes"] for x in primary) else "未定")
    return dict(status=status, primary=primary, extra=[contrast(data, *k) for k in EXTRA])


def compute(root=REPORT, approved=Path("tasks/04i-reviewed.json")):
    folder = root/"records"
    receipt, review = read(root/"receipt.json"), read(approved)
    commit = receipt["commit"]
    require(review["commit"] == commit and review["plan_commit"] == LOCK
            and re.fullmatch("[0-9a-f]{40}", commit) and lf(folder/"seal.json") == receipt["seal"],
            "回执和审查未绑定")
    seal = read(folder/"seal.json")
    reference = evidence()
    keys = reference["sources"]
    files = {k+".json" for k in keys} | {"registration.json"}
    require(seal["files"].keys() == files and seal["commit"] == commit
            and {p.name for p in folder.iterdir()} == files | {"seal.json"}, "封存不完整")
    for name, sha in seal["files"].items():
        require(lf(folder/name) == sha, "封存文件变化 " + name)
    reg = read(folder/"registration.json")
    require(all(reg[k] == v for k, v in reference.items()) and reg["commit"] == commit
            and (reg["nodes"], reg["graphs"], reg["threads"], reg["device"]) == (NODES,512,1,"cpu")
            and reg["orders"]["16"] == ORDER16 and re.fullmatch("[a-f0-9]{64}", reg["orders"]["128"])
            and 0 < reg["start_ns"] < seal["done_ns"] and 0 < seal["cpu_seconds"] < LIMIT,
            "登记或时限不符")
    entries, data, errors, edge_counts = {}, {}, [], set()
    for key, src in keys.items():
        row = read(folder/(key+".json"))
        require(row["key"] == key and row["source"] == src and row["commit"] == commit
                and row["order"] == reg["orders"][str(src["batch"])], "来源、顺序或编号不符")
        family, arm = src["family"], src["arm"]
        old = read((G if arm.endswith("norm") else F)/"probes"/(key+".json"))
        err = reproduce(row["previous"], old["activities"], family)
        require(row["errors"] == err, "复现记录被改写")
        errors.append(err)
        raw = row["sites"]
        require(raw.keys() == set(locations(family)) and
                (family != "gin" or raw["sent"] == raw["block3"]), "位置不符")
        edge_counts.update(x["edges"] for x in raw.values())
        views = {s: summarize(x, 0 if s == "embed" else src["steps"], 110 if family == "gin" else 60)
                 for s, x in raw.items()}
        entries[key] = data[family, arm, src["seed"]] = views
    require(len(edge_counts) == 1 and len(data) == 61, "原边或配对数不符")
    result = dict(commit=commit, seal=receipt["seal"], models=len(data), edges=edge_counts.pop(),
                  seconds=(seal["done_ns"]-reg["start_ns"])/1e9, cpu_seconds=seal["cpu_seconds"],
                  reproduction={k: max(e[k] for e in errors) for k in errors[0]},
                  records=entries, **decide(data))
    json.dumps(result, allow_nan=False)
    return result


if __name__ == "__main__":
    print(json.dumps(compute(), ensure_ascii=False, allow_nan=False, indent=2, sort_keys=True))
