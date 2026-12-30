"""独立复算。只对匿名正确指示和拟合元数据计数，不读图、真值、模型或逐图预测。"""
from __future__ import annotations

from fractions import Fraction
import json
import math
import sys

from .common import (ALL, NEURAL, RIVALS, SPLITS, TASKS, TRAD, allow_only, check, digest,
                     fetch, private, record)
from .recording import check_record, finish, location, stamp
from .report_io import reports_for


def mean(data):
    return sum(data)/len(data)


def var(data):
    a = mean(data)
    return sum((x-a)**2 for x in data)/(len(data)-1)


def require_same(a, b, path, error):
    if isinstance(b, dict):
        check(isinstance(a, dict) and a.keys() == b.keys(), path+" keys")
        for name, item in b.items():
            require_same(a[name], item, path+"/"+name, error)
    elif isinstance(b, list):
        check(isinstance(a, list) and len(a) == len(b), path+" length")
        for index, (x, y) in enumerate(zip(a, b, strict=True)):
            require_same(x, y, f"{path}/{index}", error)
    elif isinstance(b, (float, Fraction)):
        check(type(a) in (float, int) and math.isfinite(a), path+" numeric")
        gap = abs(a-float(b))
        check(gap < 1e-9, path+" mismatch")
        error["max_abs"] = max(error["max_abs"], gap)
        error["numeric"] += 1
    else:
        check(type(a) is type(b) and a == b, path+" discrete")
        error["exact"] += 1


def beta_fraction(a, b, x):
    # 正则化不完全 beta 的连分式，偶数和奇数项成对递推。
    def guard(x):
        return x if abs(x) > 1e-280 else math.copysign(1e-280, x)
    u = 1.
    v = 1/guard(1-(a+b)*x/(a+1))
    acc = v
    for n in range(1, 501):
        j = a+2*n
        for term in (n*(b-n)*x/((j-1)*j), -(a+n)*(a+b+n)*x/(j*(j+1))):
            u = guard(1+term/u)
            v = 1/guard(1+term*v)
            mult = u*v
            acc *= mult
        if abs(mult-1) < 3e-15:
            return acc
    raise ArithmeticError("beta convergence")


def upper(x, df):
    if x == 0:
        return .5
    a, b = df/2, .5
    # 同时求互补自变量，避免在零附近做 1 - 近似 1。
    z, q = df/(df+x*x), x*x/(df+x*x)
    h = math.exp(math.lgamma(a+b)-math.lgamma(a)-math.lgamma(b)
                 + a*math.log(z)+b*math.log(q))
    prob = (h*beta_fraction(a, b, z)/a if z < (a+1)/(a+b+2) else
            1-h*beta_fraction(b, a, q)/b)
    return prob/2 if x > 0 else 1-prob/2


def critical(df):
    low, high = 0., 10.
    for _ in range(60):
        mid = (low+high)/2
        if upper(mid, df) > .025:
            low = mid
        else:
            high = mid
    return (low+high)/2


def compare(left, right, k):
    rows = [[a-b for a, b in zip(r, s, strict=True)] for r, s in zip(left, right, strict=True)]
    n = len(rows)
    by_row = [mean(row) for row in rows]
    cols = [mean(c) for c in zip(*rows, strict=True)]
    group = 256//k
    sets = [cols[i:i+group] for i in range(0, 256, group)]
    u = var(by_row)/n
    v = sum(var(part)*Fraction(group, 256**2) for part in sets)
    df = float((u+v)**2 / (u*u/(n-1)+v*v/(256-k))) if u+v else float(n-1)
    se = max(math.sqrt(u+v), 1./512)
    gap = mean(by_row)
    radius = critical(df)*se
    return dict(gap=gap, by_row=by_row, by_variant=[mean(z) for z in sets],
                U=u, V=v, se=se, df=df, lower=float(gap)-radius, upper=float(gap)+radius,
                one_sided_p=upper(float(gap)/se, df))


def summarize(data, k, nb, ns):
    check(len(data) == nb and all(len(b) == ns for b in data), "fit count")
    stack = [entry for run in data for entry in run]
    check(all(len(entry) == 256 and all(len(pair) == 2 and all(type(v) is int and
          v in (0, 1) for v in pair) for pair in entry) for entry in stack), "hit format")
    totals = [[sum(pair) for pair in entry] for entry in stack]
    def describe(values):
        return dict(mean=mean(values), sd=math.sqrt(var(values)) if len(values)>1 else None,
                    min=min(values), max=max(values))
    def summary(v, what):
        denom = 2 if what == "graph" else 1
        raw = v if denom == 2 else [[int(n == 2) for n in row] for row in v]
        per = [Fraction(sum(z), 256*denom) for z in raw]
        scores = [per[i:i+ns] for i in range(0, len(per), ns)]
        width = 256//k
        by_var = [Fraction(sum(sum(z[i:i+width]) for z in raw), width*nb*ns*denom)
                  for i in range(0, 256, width)]
        return dict(mean=mean(per), model_values=scores,
                    between_draws=describe([mean(x) for x in scores]) if nb == 8 else None,
                    within_draws=[describe(x) for x in scores] if ns > 1 else None,
                    by_variant=by_var)
    desc = dict(accuracy=summary(totals, "graph"), pair=summary(totals, "pair"),
                both_wrong=Fraction(sum(r.count(0) for r in totals), 256*nb*ns),
                one_right=Fraction(sum(r.count(1) for r in totals), 256*nb*ns),
                draws=nb, models_per_draw=ns)
    if nb == 8:
        values = [[Fraction(sum(c), 2*ns) for c in zip(*totals[i:i+ns], strict=True)]
                  for i in range(0, len(totals), ns)]
    else:
        values = [[Fraction(v, 2) for v in totals[j % ns]] for j in range(5)]
    return desc, values

def indicators(meta):
    """按独立的候选顺序和行数重建每项诊断。"""
    flags = {}
    odd = []
    for t in TASKS:
        flags[t] = {"small": {}, "full": {}}
        for size, draws in (("small", list(range(8))), ("full", [8])):
            for a in ALL:
                ids = []
                low = late = edge = limited = 0
                for b in draws:
                    m = meta[f"{t}-{b}"][a]
                    n = 128 if b < 8 else 2048
                    check((m["t_size"], m["v_size"]) == (n, n//4), "sample sizes")
                    if a in NEURAL:
                        exclude = t.startswith("B") and a in ("gat", "sage")
                        if exclude:
                            for j in range(4):
                                c = m["screen"][j]
                                if c["valid"] != n//8 or c["train"] != n//2:
                                    odd.append(dict(task=t, bag=b, alg=a, grid=j,
                                                    valid=c["valid"], train=c["train"]))
                        winner = sorted((n//4-c["valid"], c["loss"], i) for i, c in
                                        enumerate(m["screen"]) if not exclude or i >= 4)[0][-1]
                        check(len(m["confirm"]) == (2 if b < 8 else 5), "seeds")
                        for c in m["confirm"]:
                            check(c["grid"] == winner, "independent winner")
                            low += int(Fraction(c["train"], n) <= Fraction(13, 25))
                            late += int(c["reason"] == "limit" and
                                        c["best_tick"] > (45 if b < 8 else 76))
                    elif a == "tree":
                        z = m["grid"]
                        winner = sorted((n//4-g["valid"], g["loss"], j) for j, g in enumerate(z))[0][-1]
                        g = z[winner]
                        limited += int(g["ticks"] == 400 and g["best_tick"] > 380)
                    else:
                        scores = [g["valid"] for g in m["grid"]]
                        winner = scores.index(max(scores))
                        if winner % 7 in (0, 6):
                            edge += 1
                            near = winner+1 if winner % 7 == 0 else winner-1
                            limited += int(scores[near] < scores[winner])
                    check(m["chosen"] == winner, "selected config")
                    ids.append(winner)
                if a in NEURAL:
                    bound = 8 if size == "small" else 3
                    info = dict(selected=ids, confirmations=16 if bound == 8 else 5, low_train=low,
                                late_best=late, limited=low >= bound or late >= bound)
                else:
                    info = dict(selected=ids, packages=len(draws), limited_count=limited,
                                limited=limited >= (4 if size == "small" else 1))
                    if a != "tree":
                        info.update(boundary=edge, tied_boundary=edge-limited)
                flags[t][size][a] = info
    return flags, odd


def independent(load, flags):
    cells, claims, raw = {}, {}, []
    for task in TASKS:
        k = 2 if task.startswith("B") else 8
        for split in SPLITS:
            hits = load(task, split)
            for size, nb, multi in (("small", 8, 2), ("full", 1, 5)):
                z = "/".join([task, size, split])
                model, rows = {}, {}
                for name in ALL:
                    model[name], rows[name] = summarize(hits[size][name], k, nb,
                                                        1 if name in TRAD else multi)
                    model[name]["limited"] = flags[task][size][name]["limited"]
                acc = {a: model[a]["accuracy"]["mean"] for a in ALL}
                order = sorted(acc, key=acc.get, reverse=True)
                for name in ALL:
                    model[name]["rank"] = 1+[acc[h] for h in order].index(acc[name])
                cells[z] = dict(order=order, results=model,
                                first=[a for a in order if acc[a] == max(acc.values())],
                                at_least_99=[a for a in order if 100*acc[a] >= 99],
                                gin0_minus_gineps=compare(rows["gin0"], rows["gineps"], k))
                for target in ("gin0", "gineps"):
                    key = z+"/"+target
                    refs = {}
                    for a in RIVALS:
                        obj = compare(rows[target], rows[a], k)
                        obj["pair_gap"] = model[target]["pair"]["mean"]-model[a]["pair"]["mean"]
                        refs[a] = obj
                    largest = max(p["one_sided_p"] for p in refs.values())
                    raw.append((largest, key))
                    claims[key] = dict(comparisons=refs, intersection_p=largest,
                                       min_gap=acc[target]-max(acc[a] for a in RIVALS),
                                       min_pair_gap=min(p["pair_gap"] for p in refs.values()),
                                       min_low=min(p["lower"] for p in refs.values()),
                                       restricted=[a for a in (target, *RIVALS) if model[a]["limited"]],
                                       ranked_first=acc[target] == max(acc.values()))
    check(len(raw) == 32, "hypothesis count")
    passed = []
    for p, key in raw:
        # 同分在 Holm 中取该并列组第一个位置的乘数即可。
        q = min(1., max(v*sum(w >= v for w, _ in raw) for v, _ in raw if v <= p))
        info = claims[key]
        failures = []
        if info["min_gap"] < Fraction(1, 50):
            failures.append("margin")
        if info["min_pair_gap"] <= 0:
            failures.append("whole_pair")
        if info["min_low"] <= 0:
            failures.append("intervals")
        if q > .05:
            failures.append("holm")
        if info["restricted"]:
            failures.append("unrestricted")
        info.update(holm_p=q, failed=failures, passes=not failures)
        if not failures:
            passed.append(key)
    return dict(cells=cells, claims=claims, passed=sorted(passed))


def compare_report(load, flags, scores):
    expected = independent(load, flags)
    out = dict(max_abs=0., exact=0, numeric=0)
    for key, value in expected.items():
        require_same(scores[key], value, key, out)
    out.update(cells=len(expected["cells"]), claims=len(expected["claims"]),
               contrasts=sum(len(v["comparisons"]) for v in expected["claims"].values()),
               passed=expected["passed"])
    return out

def main():
    s, d, rev = location()
    reports_for(s, ("recheck.json",))
    expected, = sys.argv[1:]
    work = s/"run1"
    doc = stamp("verified", rev)
    sc = check_record(s, "scored", expected)
    pred = check_record(s, "predicted", sc["predicted_sha"])
    diag = check_record(s, "diagnosed", pred["diagnosed_sha"])
    check(diag["report"] == sc["training_sha"] and len(sc["correct_sha"]) == 8, "chain")
    # 仅读本次评分的匿名正确指示，屏蔽图、配对、训练目录以及原始预测。
    allow_only(d, work, [work/"correct", work/"verified.json"])
    training = fetch(s/"reports"/"training.json", sc["training_sha"])
    meta = fetch(s/"reports"/"fit-records.json", diag["files"]["fit-records.json"])
    scores = fetch(s/"reports"/"scores.json", sc["scores_sha"])
    check(scores["predicted_sha"] == sc["predicted_sha"] and
          scores["training_sha"] == sc["training_sha"] and scores["predictions"] == 626688,
          "score provenance")
    flags, odd = indicators(meta)
    check(flags == training["diagnostics"] and odd == training["ineligible_nonchance"],
          "independent flags")
    seen = set()
    def load(t, p):
        name = f"{t}-{p}.json"
        check(name not in seen, "duplicate")
        seen.add(name)
        path = work/"correct"/name
        private(path, 0)
        try:
            path.chmod(0o400)
            raw = path.read_bytes()
        finally:
            path.chmod(0)
            private(path, 0)
        check(digest(raw) == sc["correct_sha"][name], "anonymous hit file")
        return json.loads(raw)
    result = compare_report(load, flags, scores)
    check(len(seen) == 8, "verification coverage")
    out = dict(stats=result, scored_sha=expected, scored=sc, diagnosed=diag, code=rev,
               no_graphs=True, no_models=True, no_raw_predictions=True, flags_rebuilt=True)
    doc.update(scored_sha=expected, audit_sha=record(s/"reports"/"recheck.json", out))
    print("verified counts", result["cells"], result["contrasts"], result["max_abs"], flush=True)
    finish(s, doc)


if __name__ == "__main__":
    main()
