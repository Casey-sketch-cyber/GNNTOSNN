"""05a 只读复算。唯一输入为匿名周汇总及其主、敏感性结果，不依赖训练和计分代码。"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path

import numpy as np


METHODS = "gin gcn sage gatv2 pna ginmean sets gru transformer full time logit constant".split()
DRAWS = 50000


def require(test):
    if not test:
        raise ValueError("汇总复算与预设或原表不符")


def counts(group, link):
    # 先把非空周按实际周号分组。连续四周组不跨越空周挪动。
    pack = np.column_stack([group[name] for name in ("pos", "neg", "tp", "tn")])
    joint = np.asarray(group["twice"])
    n = len(link)
    require(pack.shape == (n, 4) and joint.shape == (n, n) and np.issubdtype(pack.dtype, np.integer)
            and np.issubdtype(joint.dtype, np.integer) and np.min(pack) >= 0 and np.min(joint) >= 0)
    require(np.all(pack[:, 2:] <= pack[:, :2]) and np.all(joint <= 2*np.outer(pack[:, 0], pack[:, 1])))
    total = link.T@pack
    twice = (link.T@joint)@link
    a, b, c, d = map(int, total.sum(0))
    exact = {"accuracy": Fraction(c+d, a+b), "balanced": (Fraction(c, a)+Fraction(d, b))/2,
             "auc": Fraction(int(twice.sum()), 2*a*b)}
    require(all(abs(group["metrics"][k]-float(v)) < 1.e-14 for k, v in exact.items()))
    return exact, total, twice


def resample(rng, pos, neg):
    w = len(pos)
    require(w > 1 and pos.sum() > 0 and neg.sum() > 0)
    pending = np.arange(DRAWS)
    result = np.empty((DRAWS, w), dtype=np.float64)
    while len(pending):
        indices = rng.integers(0, w, (len(pending), w), dtype=np.int64)
        cube = np.zeros_like(indices)
        np.add.at(cube, (np.arange(len(pending))[:, None], indices), 1)
        result[pending, :] = cube
        pending = pending[(cube@pos == 0) | (cube@neg == 0)]
    return result


def verify_weekly(stats, observed, primary, width):
    data = stats["stats"]
    require(set(data) == set(METHODS) == set(observed["metrics"]))
    raw = stats["week_bins"]
    require(raw == sorted(set(raw)) and min(raw) >= 0 and max(raw) <= 46)
    bins = sorted(set(i//width for i in raw))
    link = np.array([[int(x//width == col) for col in bins] for x in raw], dtype=np.int64)
    w = len(bins)
    report = observed["main" if width == 1 else "sensitivity"]
    require(report["week_bins"] == bins and report["seed"] == 51917 and report["draws"] == DRAWS)
    require(set(report["contrasts"]) == set(METHODS[1:]))
    rng = np.random.Generator(np.random.PCG64(51917))
    _, control, _ = counts(data["gin"][0], link)
    require(int(control[:, 0].sum()) == observed["positive"] and
            int(control[:, :2].sum()) == observed["n"])
    sample = resample(rng, control[:, 0], control[:, 1])
    denom = sample@control[:, :2].astype(float)
    draws = np.arange(DRAWS)[:, None]
    metrics = primary, "auc"
    largest, gates = 0., {}
    for key in METHODS:
        rows = data[key]
        n = len(rows)
        require(n == (1 if key in ("logit", "constant") else 8))
        if n == 8:
            seeds = rng.integers(8, size=(DRAWS, n), dtype=np.int64)
        series, avg = [], []
        for i, row in enumerate(rows):
            exact, table, concordance = counts(row, link)
            require(np.array_equal(control[:, :2], table[:, :2]))
            avg.append([exact[k] for k in metrics])
            for k in row["metrics"]:
                require(row["metrics"][k] == observed["metrics"][key][k]["individual"][i])
            hits = sample@table[:, 2:].astype(float)
            balanced = (hits/denom).sum(1)/2
            acc = hits.sum(1)/denom.sum(1)
            au = ((sample@concordance.T.astype(float))*sample).sum(1)/(2*denom.prod(1))
            series.append(np.column_stack([acc if primary == "accuracy" else balanced, au]))
        for name, result in observed["metrics"][key].items():
            v = result["individual"]
            require(len(v) == n and abs(sum(v)/n-result["mean"]) < 1.e-14)
            sd = math.sqrt(sum((x-sum(v)/n)**2 for x in v)/(n-1)) if n > 1 else 0.
            require(abs(sd-result["sd"]) < 1.e-14)
        sims = series[0] if n == 1 else np.stack(series)[seeds, draws, :].mean(axis=1)
        point = [sum(vals)/n for vals in zip(*avg, strict=True)]
        if key == "gin":
            center, reference = point, sims
            continue
        gates[key] = True
        for col, label in enumerate(metrics):
            actual = report["contrasts"][key][label]
            delta = 100*(center[col]-point[col])
            values = (reference[:, col]-sims[:, col])*100
            radius = math.sqrt(8*w/((w-1)*7))*float(values.std(ddof=1))*2.365
            lo, hi = np.percentile(values, [2.5, 97.5], method="linear")
            a, b = min(lo, float(delta)-radius), max(hi, float(delta)+radius)
            errors = [abs(x-y) for x, y in zip(
                (float(delta), radius, lo, hi, a, b),
                (actual["delta"], actual["radius"], *actual["percentile"], *actual["envelope"]), strict=True)]
            largest = max(largest, *errors)
            pass_edge = delta >= Fraction(1, 2) and a > 0
            reversed_edge = delta <= Fraction(-1, 2) and b < 0
            require(largest < 1.e-9 and pass_edge == actual["passed"] and reversed_edge == actual["reverse"])
            gates[key] = gates[key] and bool(pass_edge)
    graph = all(gates[k] for k in ("gcn", "sage", "gatv2", "pna"))
    all_methods = all(v for k, v in gates.items() if k != "ginmean")
    require((graph, all_methods) == (report["graph"], report["all_rivals"]))
    return dict(width=width, groups=w, contrasts=len(gates), max_error_pp=float(largest),
                graph=graph, all_rivals=all_methods, matched=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    args = ap.parse_args()
    one, two = (args.folder/n for n in ("results.json", "weekly.json"))
    raw = two.read_bytes()
    observed = json.loads(one.read_bytes())
    require(hashlib.sha256(raw).hexdigest() == observed["weekly"] and observed["primary"] in ("accuracy", "balanced"))
    weekly = json.loads(raw)
    report = {k: verify_weekly(weekly, observed, observed["primary"], j)
              for k, j in [("main", 1), ("sensitivity", 4)]}
    print(json.dumps(dict(results=hashlib.sha256(one.read_bytes()).hexdigest(),
                          weekly=observed["weekly"], draws=DRAWS, **report), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
