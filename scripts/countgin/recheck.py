"""只靠标准库、匿名计数和匿名训练记录独立复算。禁止依赖主计算模块。"""
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from fractions import Fraction as Q
from pathlib import Path

SETS = {"rb": (2000, 2), "r5": (4999, 5), "n1": (4110, 2)}
NET = ("gin", "ginr", "gind", "gindr", "mean", "meanr", "meand", "meandr",
       "linear", "gcn", "sage", "pna", "deepsets", "broadcast", "switch")
OTHER = ("size", "degree", "local", "ldp", "wl", "oa")
ALL = NET+OTHER
REFERENCE = ("meand", "linear", "gcn", "sage", "pna", "deepsets")+OTHER
EDGES = ("broadcast", "switch")
METRICS = ("accuracy", "balanced", "group")


def require(ok, label):
    if not ok:
        raise ValueError("独立复算不一致 "+label)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def unpack(path):
    return json.loads(path.read_bytes())


def stamp(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False)+"\n").encode()


def integral(a):
    # t9 令 x=3tan(a)，密度乘 dx 与 cos(a)^8 成正比。从 0 积到 a。
    s, c = math.sin(a), math.cos(a)
    v = a
    for p in (2, 4, 6, 8):
        v = (s*c**(p-1)+(p-1)*v)/p
    return v


def quantile_t9():
    a, b = 0., math.pi/2
    target = .95*integral(b)
    for _ in range(74):
        mid = (a+b)/2
        if integral(mid) < target:
            a = mid
        else:
            b = mid
    return 3*math.tan(mid)


def quartiles(numbers):
    z = sorted(numbers)
    result = []
    for num in range(5):
        i, r = divmod(num*(len(z)-1), 4)
        result.append((z[i]*(4-r)+z[min(i+1, len(z)-1)]*r)/4)
    return result


def held(row, sizes, groups, k):
    matrix = row["confusion"]
    require(len(matrix) == k and all(len(line) == k for line in matrix)
            and all(type(c) is int and c >= 0 for line in matrix for c in line)
            and [sum(line) for line in matrix] == sizes, "混淆矩阵")
    wrong = sum(v for i, line in enumerate(matrix) for j, v in enumerate(line) if i != j)
    err = [Q(n-line[i], n) for i, (line, n) in enumerate(zip(matrix, sizes, strict=True))]
    by_size = row["by_size"]
    require(all(type(t) is int for item in by_size for t in item)
            and all(0 <= h <= n and n > 0 and s > 0 and n % s == 0 for s, n, h in by_size)
            and len({s for s, _, _ in by_size}) == len(by_size)
            and sum(n//s for s, n, _ in by_size) == groups
            and sum(n for _, n, _ in by_size) == sum(sizes)
            and sum(n-h for _, n, h in by_size) == wrong, "签名计数守恒")
    group_err = sum(Q(n-h, s) for s, n, h in by_size)
    return (100-Q(100*wrong, sum(sizes)), 100-100*statistics.mean(err),
            100-100*group_err/groups)


def verify_inputs(key, counts, trials, info):
    n, k = SETS[key]
    split = info["split"]
    rows = split["fold_classes"]
    require(len(counts) == len(rows) == len(split["fold_groups"]) == 10 and len(trials) == 1290
            and sum(r["final"] for r in trials) == 510 and info["graphs"] == n
            and [sum(col) for col in zip(*rows, strict=True)] == split["classes"]
            and sum(split["classes"]) == n and len(split["classes"]) == k
            and sum(split["fold_groups"]) == split["groups"], "折数或图数")
    for i in range(10):
        require(set(counts[i]) == set(ALL), "计分名单")
        structure = None
        for name in ALL:
            ids = [5211, 5212, 5213] if name in NET else [5210]
            require([r["seed"] for r in counts[i][name]] == ids, "编号")
            for r in counts[i][name]:
                shape = [b[:2] for b in r["by_size"]]
                if structure is None:
                    structure = shape
                require(structure == shape, "签名大小随方法改变")
        h, v = rows[i], rows[(i+1) % 10]
        t = [a-b-c for a, b, c in zip(split["classes"], h, v, strict=True)]
        part = [r for r in trials if r["fold"] == i]
        require(len(part) == 129 and set(r["method"] for r in part) == set(ALL)
                and sum(r["final"] for r in part) == 51, "拟合名单")
        for r in part:
            require((r["nt"], r["nv"], r["majority"]) == (sum(t), sum(v), max(t))
                    and 0 <= r["train_correct"] <= r["nt"] and 0 <= r["v_correct"] <= r["nv"]
                    and 1 <= r["chosen"] <= r["stopped"] and 0 < r["seconds"] < math.inf
                    and all(len(r[s]) == 64 for s in ("trial", "hash", "reload")), "训练登记")
            if r["method"] in NET:
                require(r["stopped"] <= 200 and
                        (r["stopped"] == 200 or r["stopped"] == r["chosen"]+30)
                        and 1 <= r["old"][0] <= r["old"][1] <= min(r["stopped"], 100)
                        and (r["old"][1] == 100 or r["old"][1] == r["old"][0]+15)
                        and 0 <= r["old_v"][0] <= r["nv"] and r["old"][0] <= r["chosen"]
                        and (r["old_v"][0], -r["old_v"][1]) <= (r["v_correct"], -r["v_loss"])
                        and all(0 <= r[s] < math.inf for s in ("v_loss", "train_loss"))
                        and all(len(r[s]) == 64 for s in ("initial", "weights", "order")),
                        "新旧选轮或数值")
            elif r["method"] in ("size", "degree", "local"):
                require(r["stopped"] <= 400 and 0 <= r["v_loss"] < math.inf and
                        (r["stopped"] == 400 or r["stopped"] == r["chosen"]+45
                         or r["terminal"]), "树的轮数或验证损失")
            else:
                require(r["chosen"] == r["stopped"] == 1 and r["v_loss"] is None, "SVM 数值")
        for seed in (5211, 5212, 5213):
            initials = {r["initial"] for r in part if r["seed"] == seed and
                        r["method"] in NET[:8]+EDGES}
            require(len(initials) == 1, "配对初值")


def training(name, rows):
    chosen, previous, picked = [], [], []
    method = [r for r in rows if r["method"] == name]
    for i in range(10):
        jobs = [r for r in method if r["fold"] == i]
        screen = [r for r in jobs if r["seed"] == 5210]
        final = [r for r in jobs if r["final"]]
        require(sorted(r["config"] for r in screen) == list(range(4)), "筛选网格")
        best = min(screen, key=lambda r: (-r["v_correct"], r["v_loss"] or 0, r["config"]))
        chosen.append(best["config"])
        if name in NET:
            old = min(screen, key=lambda r: (-r["old_v"][0], r["old_v"][1], r["config"]))
            previous.append(old["config"])
            require(len(jobs) == 7 and sorted(r["seed"] for r in final) == [5211, 5212, 5213]
                    and all(r["config"] == best["config"] for r in final), "神经入选")
        else:
            require(len(jobs) == 4 and final == [best], "传统入选")
        picked.extend(final)
    out = {"train": statistics.mean([Q(100*r["train_correct"], r["nt"]) for r in picked]),
           "valid": statistics.mean([Q(100*r["v_correct"], r["nv"]) for r in picked]),
           "selection": [chosen.count(j) for j in range(4)],
           "selected": quartiles(r["chosen"] for r in picked),
           "stopped": quartiles(r["stopped"] for r in picked), "limited": False,
           "seconds": math.fsum(r["seconds"] for r in method)}
    if name in NET:
        full = sum(r["stopped"] >= 200 for r in picked)
        low = sum(Q(r["train_correct"], r["nt"])-Q(r["majority"], r["nt"]) <= Q(1, 50)
                  for r in picked)
        nparam, = {r["parameters"] for r in method}
        out.update(parameters=nparam, train_loss=statistics.mean(r["train_loss"] for r in picked),
                   v_loss=statistics.mean(r["v_loss"] for r in picked),
                   at_cap=full, near_majority=low, limited=(max(low, full) >= 15),
                   old_selected=quartiles(r["old"][0] for r in picked),
                   old_stopped=quartiles(r["old"][1] for r in picked),
                   selected_later=sum(r["chosen"] != r["old"][0] for r in picked),
                   screen_changed=sum(x != y for x, y in zip(previous, chosen, strict=True)))
    return out


def models(name, counts, info, k):
    split = info["split"]
    array = [[held(r, split["fold_classes"][i], split["fold_groups"][i], k)
              for r in fold[name]] for i, fold in enumerate(counts)]
    values = {kind: [statistics.mean(run[j] for run in row) for row in array]
              for j, kind in enumerate(METRICS)}
    result = {kind: statistics.mean(series) for kind, series in values.items()}
    result.update(folds=values["accuracy"], sd_folds=statistics.stdev(values["accuracy"]))
    if name in NET:
        result["seed_means"] = [statistics.mean(f[i][0] for f in array) for i in range(3)]
        result["within_fold_sd"] = statistics.mean(statistics.stdev(run[0] for run in f)
                                                   for f in array)
    return values, result


def differences(observations, crit):
    """方差用精确分数计算。单折加减后求均值，t 分位数由积分给出。"""
    d = statistics.mean(observations)
    v = sum((p-d)**2 for p in observations)/9
    span = crit*math.sqrt(Q(9, 40)*v)
    return dict(mean=d, lo=d-span, hi=d+span, sd=math.sqrt(v), folds=observations,
                positive=len([p for p in observations if p > 0]), tied=observations.count(0))


def interactions():
    # 按阅读顺序手列加减两侧，避免与主程序共用系数表。
    return {
        "plain_gap": ("gin", "mean"),
        "explicit_gap": ("gind", "meand"),
        "gap_reduction": ("gin meand", "mean gind"),
        "gin_d": ("gind", "gin"), "mean_d": ("meand", "mean"),
        "sum_plain_gap": ("ginr", "meanr"),
        "sum_explicit_gap": ("gindr", "meandr"),
        "sum_gap_reduction": ("ginr meandr", "meanr gindr"),
        "sum_gin_d": ("gindr", "ginr"), "sum_mean_d": ("meandr", "meanr"),
        "readout_gin": ("ginr", "gin"), "readout_mean": ("meanr", "mean"),
        "readout_gind": ("gindr", "gind"), "readout_meand": ("meandr", "meand"),
        "readout_plain_gap_change": ("ginr mean", "meanr gin"),
        "readout_explicit_gap_change": ("gindr meand", "meandr gind"),
        "degree_over_size": ("degree", "size"), "local_over_degree": ("local", "degree")}


def reproduce(key, ds, counts, trials, crit):
    verify_inputs(key, counts, trials, ds)
    benchmark, registry, info = {}, {}, {}
    for name in ALL:
        benchmark[name], registry[name] = models(name, counts, ds, SETS[key][1])
        info[name] = training(name, trials)
    change = ds["switch"]
    require(ds["edges"] > 0 and change["input_identical"], "换边前置条件")
    enough = (Q(change["unchanged"], ds["graphs"]) < Q(1, 2)
              and Q(change["removed"], ds["edges"]) >= Q(1, 5))
    require(change["sufficient"] == enough, "换边强度")

    def paired(left, right):
        def value(row, what, index):
            return sum(benchmark[m][what][index] for m in row.split())
        return {metric: differences([value(left, metric, f)-value(right, metric, f)
                                     for f in range(10)], crit) for metric in METRICS}

    flags, contrasts = {}, {}
    for m in ALL:
        if m == "gind":
            continue
        p = paired("gind", m)
        p["limited"] = info[m]["limited"] or info["gind"]["limited"]
        p["switch_sufficient"] = m != "switch" or enough
        if m not in EDGES+REFERENCE:
            state = "descriptive"
        elif p["limited"] or not p["switch_sufficient"]:
            state = "unresolved"
        elif p["accuracy"]["mean"] < 2 or p["accuracy"]["lo"] <= 0:
            state = "missed"
        else:
            state = "met"
        p["status"] = state
        p["pass"] = None if state == "descriptive" else state == "met"
        flags[m] = p
    for name, (left, right) in interactions().items():
        comp = paired(left, right)
        comp["limited_methods"] = [m for m in NET if info[m]["limited"] and
                                   m in left.split()+right.split()]
        contrasts[name] = comp

    def status(names):
        kinds = Counter(flags[m]["status"] for m in names)
        if kinds["missed"]:
            return "mixed" if kinds["unresolved"] else "missed"
        return "met" if kinds["met"] == len(names) else "unresolved"

    rank = sorted(ALL, key=lambda r: -registry[r]["accuracy"])
    statuses = dict(strong=status(REFERENCE), adjacency=status(EDGES), sum=status(["meand"]))
    decision = {k: v == "met" for k, v in statuses.items()}
    decision.update(status=statuses, strong_pass=[m for m in REFERENCE if flags[m]["pass"]],
                    top_by_mean=[m for m in rank if registry[m]["accuracy"] == registry[rank[0]]["accuracy"]])
    return dict(models=registry, diagnostics=info, paired=flags, contrasts=contrasts, decision=decision)


def compare(expected, actual, path, deviations):
    if isinstance(expected, dict):
        require(set(expected) == set(actual), path)
        for key in expected:
            compare(expected[key], actual[key], path+"/"+key, deviations)
    elif isinstance(expected, list):
        require(len(expected) == len(actual), path)
        for i, (a, b) in enumerate(zip(expected, actual, strict=True)):
            compare(a, b, path+f"/{i}", deviations)
    elif isinstance(expected, (float, Q)):
        require(type(actual) in (int, float) and math.isfinite(actual), path)
        err = abs(float(expected)-actual)
        deviations.append(err)
        require(err <= 1.e-7, path)
    else:
        require(type(expected) is type(actual) and expected == actual, path)


def verify(root, report):
    summary = unpack(report/"summary.json")
    require(set(summary["datasets"]) == set(SETS) and set(summary["inputs"]) ==
            {"counts", "trials", "manifest", "predicted", "fitted", "scored"}, "清单")
    for key, expected in summary["inputs"].items():
        require(sha(root/(key+".json")) == expected, "文件摘要 "+key)
    require((root/"score.sha256").read_bytes() == (summary["inputs"]["scored"]+"\n").encode(),
            "计分程序独立输出摘要")
    marker, records, trials, meta = (unpack(root/(key+".json"))
                                    for key in ("scored", "counts", "trials", "manifest"))
    f, p = (unpack(root/n) for n in ("fitted.json", "predicted.json"))
    require(marker["folds"] == 30 and marker["opened"] ==
            [f"{k}/Y{i}.npz" for k in SETS for i in range(10)]
            and f["freeze"] == p["frozen_models"] == marker["freeze"]
            and p["sealed"] == marker["sealed"], "阶段回执")
    require(marker["counts"] == summary["inputs"]["counts"] and
            marker["trials"] == summary["inputs"]["trials"]
            and marker["predicted"] == summary["inputs"]["predicted"]
            and marker["manifest"] == summary["inputs"]["manifest"]
            and marker["closed"] and marker["labels_opened_once"], "计分证据")
    require(marker["fragments"] == {f"{key}-{i}.json": hashlib.sha256(stamp(f)).hexdigest()
                                    for key in SETS for i, f in enumerate(records[key])}, "折级摘要")
    checks, crit = {}, quantile_t9()
    for key in SETS:
        result = reproduce(key, meta["datasets"][key], records[key], trials[key], crit)
        errors = []
        compare(result, summary["datasets"][key], key, errors)
        checks[key] = {"numeric_comparisons": len(errors), "max_abs_diff": max(errors),
                       "decision": result["decision"],
                       "descending": sorted(ALL, key=lambda r: -result["models"][r]["accuracy"])}
    return {"t975_df9": crit, "datasets": checks, "tolerance": 1e-7,
            "summary": sha(report/"summary.json"), "independent": sha(Path(__file__)),
            "passed": True}


def main(root, report, target):
    results = verify(root, report)
    with target.open("xb") as f:
        f.write(stamp(results))
    print(target.name, sha(target))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
