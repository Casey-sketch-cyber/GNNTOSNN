"""独立的 B 审计。仅用 Python 标准库和各阶段的匿名记录，不导入训练或评分包。"""
from fractions import Fraction
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import fmean, stdev
import sys

NETS = ("gin", "gcn", "sage", "gat", "pna", "gated", "gt")
BASE = ("wl", "oa", "svm", "tree")
RIVALS = NETS[1:]+BASE
METHODS = NETS+("original",)+BASE
METRICS = ("accuracy", "balanced", "group")
CONFIRM = (5311, 5312, 5313)
SPLIT = "83d22192e3cedbdbddacb273b43fc46f12487d3220dae54ecd2a6cac48380dd2"
GAP = 2.e-8


def require(flag, reason):
    if not flag:
        raise ValueError(reason)


def data_file(path, expect=None):
    require(path.suffix == ".json" and not path.is_symlink(), "只读汇总 JSON")
    b = path.read_bytes()
    if expect:
        require(sha256(b).hexdigest() == expect, "摘要不符 "+path.name)
    return json.loads(b)


def encode(x):
    return (json.dumps(x, allow_nan=False, ensure_ascii=False, separators=(",", ":"),
                       sort_keys=True)+"\n").encode("utf8")


def store(path, obj):
    data = encode(obj)
    with path.open("xb") as fp:
        fp.write(data)
        fp.flush()
        os.fsync(fp.fileno())
    sha = sha256(data).hexdigest()
    require(data_file(path, sha) == obj, "输出不符")
    print(path.name, sha, flush=True)
    return sha


def precise(x, y):
    require(math.isclose(x, y, rel_tol=0., abs_tol=GAP), "复算不符")


def comparison(row):
    return (-row["hits"], row["loss"], row["best"], row["cell"])


def replay(method, row, nv, grid, tiny):
    series = row["history"]
    end = len(series)
    original = method == "gin" and row["cell"] < 4
    classic = method in BASE
    require(row["epochs"] == end and end > 0 and row["method"] == method, "轨迹登记")
    require(all(type(x[0]) is int and 0 <= x[0] <= nv and math.isfinite(x[1]) and
                x[1] >= 0 for x in series), "验证计数或损失")
    expected_epoch = min(range(end), key=lambda i: (-series[i][0], series[i][1], i))
    require(series[expected_epoch][:2] == [row["hits"], row["loss"]] and
            expected_epoch+1 == row["best"], "V 选轮")
    if classic and method != "tree":
        require(end == 1 and row["loss"] == 0 and not row["capped"], "SVM")
        return
    step = not classic and (original or row["cell"] == 0)
    horizon, wait, minimum = ((600, 55, 1) if classic else
                              (350, 65, 120) if step else (300, 35, 1))
    if not classic:
        cfg = grid["nets"][method][row["cell"]]
        require(cfg["model"] == method and cfg["cell"] == row["cell"] and
                cfg["mode"] == ("upstream" if original else "step" if step else "modern"),
                "训练族")
        rate = cfg["rate"]
        require(row["steps"] == end*(2 if tiny else 50 if step else 32), "更新总数")
        if original:
            require(rate == .01 and cfg["batch"] == (32 if row["cell"] < 2 else 128)
                    and cfg["final_drop"] == .5*(row["cell"] % 2), "作者四格")
    misses, leader, reductions = 0, None, 0
    for i, entry in enumerate(series):
        if not classic:
            if step:
                wanted = .01*2**(-(i//50))
            else:
                if misses and misses % 12 == 0:
                    reductions += 1
                wanted = rate*2**(-min(reductions, 5))
            require(entry[2] == wanted, "学习率序列")
        comp = (-entry[0], entry[1])
        if leader is None or comp < leader:
            misses, leader = 0, comp
        else:
            misses += 1
        require(i == end-1 or i+1 < minimum or misses < wait, "早停错过")
    require(misses == end-row["best"], "最近一次最优")
    if tiny and not classic:
        require(end == 2 and not row["capped"], "演练范围")
        return
    stopped = (end >= minimum and misses >= wait) or (classic and row["finished"])
    require(end <= horizon and (end == horizon or stopped), "非法停止")
    cap = end == horizon and (row["best"] >= 333 if step else not stopped)
    require(row["capped"] == cap, "上限")


def selections(m, rows, fold, ledger, tiny):
    start = next((i for i, r in enumerate(rows) if r["seed"] != 5310), len(rows))
    expected = {"wl": 32, "oa": 32, "tree": 8, "svm": 128}.get(m, 8)
    require(start == expected and [r["cell"] for r in rows[:start]] == list(range(start)),
            "筛选范围")
    for r in rows:
        replay(m, r, fold["nv"], ledger, tiny)
    choices = {m: min(rows[:start], key=comparison)}
    if m == "gin":
        choices["original"] = min(rows[:4], key=comparison)
    if m in BASE:
        wanted = [(i, 5310) for i in range(expected)]
    else:
        wanted = [(i, 5310) for i in range(8)]
        wanted += [(i, seed) for i in sorted({r["cell"] for r in choices.values()})
                   for seed in CONFIRM]
    require(wanted == [(r["cell"], r["seed"]) for r in rows], "重复、遗漏或多训练")
    for name, choice in choices.items():
        records = fold["selected"][name]
        chosen = choice["cell"]
        seeds = [5310] if name in BASE else list(CONFIRM)
        require([r["seed"] for r in records] == seeds, "复训序号")
        for r in records:
            selected = rows[wanted.index((chosen, r["seed"]))]
            require(all(r[k] == v for k, v in selected.items() if k != "history")
                    and r["cell"] == chosen and 0 <= r["train_hits"] <= fold["nt"]
                    and len(r["weights"]) == 64, "入选记录")
    if m == "gin":
        return choices[m]["cell"] >= 4
    return False


def diagnose(folds, m, record):
    selected = [z["selected"][m] for z in folds]
    conf = [r for fold in selected for r in fold]
    cells = [items[0]["cell"] for items in selected]
    n = 10 if m in BASE else 30
    require(record["choices"] == cells and record["trials"] == len(conf) == n, "确认数")
    hit_cap = sum(1 for r in conf if r["capped"])
    weak = sum(Fraction(r["train_hits"]-fold["majority"], fold["nt"]) <= Fraction(1, 50)
               for fold, rows in zip(folds, selected, strict=True) for r in rows)
    require(hit_cap == record["cap"] and weak == record["weak"], "边界与基准")
    flags = []
    if hit_cap >= n//2:
        flags.append("cap")
    if m not in BASE and weak >= 15:
        flags.append("training")
    c = g = []
    if m in ("wl", "oa", "svm"):
        c = [sum((i//8 if m == "svm" else i) % 8 == j for i in cells) for j in (0, 7)]
        if sum(c) >= 5:
            flags.append("C")
    if m == "svm":
        g = [sum(i % 8 == j for i in cells) for j in (0, 7)]
        if sum(g) >= 5:
            flags.append("gamma")
    require(c == record["c_low_high"] and g == record["gamma_low_high"] and
            record["edge_c"] == sum(c) and record["edge_gamma"] == sum(g) and
            record["limited"] == flags, "受限描述")
    return flags


def check_training(fit, part, blocks, tiny=False):
    ledger = fit["recipes"]
    require(ledger["repeats"] == list(CONFIRM) and ledger["screen"] == 5310, "种子")
    picked, duration, steps, total, extra = {}, {}, {}, 0, 0
    for k, n in (("rb", 2000), ("r5", 4999)):
        if tiny:
            n = 200
        subset = blocks[k]
        folds = fit["datasets"][k]
        require(len(subset) == 80 and len(folds) == 10, "单元数")
        sizes = part["datasets"][k]["split"]["fold_n"]
        require(sum(sizes) == n, "总图数")
        counts = {m: 0 for m in NETS+BASE}
        wall = dict(counts)
        updates = {m: 0 for m in NETS}
        for f, fold in enumerate(folds):
            require(fold["fold"] == f and fold["n"] == sizes[f] and fold["nv"] == sizes[(f+1) % 10]
                    and fold["nt"] == n-sizes[f]-sizes[(f+1) % 10]
                    and set(fold["selected"]) == set(METHODS), "折或参赛表")
            for family in (*NETS, "cpu"):
                name = f"{k}-{f}-{family}"
                info = subset[name]
                require(sha256(encode(info)).hexdigest() == fit["receipts"][name], "单元字节摘要")
                pack = {f"{k}/{r}{f}.npz": part["datasets"][k]["files"][f"{r}{f}.npz"] for r in "TV"}
                require(info["commit"] == fit["commit"] and info["key"] == k and
                        info["fold"] == f and info["family"] == family and
                        info["files"] == pack and info["opened"] == sorted(pack) and
                        all(info[x] == fold[x] for x in ("nt", "nv", "majority")), "拟合来源")
                for m in (BASE if family == "cpu" else (family,)):
                    sub = info["result"][m] if family == "cpu" else info["result"]
                    rows = sub["rows"]
                    total += len(rows)
                    counts[m] += len(rows)
                    wall[m] += sum(r["seconds"] for r in rows)
                    if m in NETS:
                        updates[m] += sum(r["steps"] for r in rows)
                    extra += int(selections(m, rows, fold, ledger, tiny))
        require(all(diagnose(folds, m, fit["diagnostics"][k][m]) ==
                    fit["diagnostics"][k][m]["limited"] for m in METHODS), "受限")
        picked[k], duration[k], steps[k] = counts, wall, updates
    require(len(fit["receipts"]) == 160 and extra == fit["extra"] and
            total == 5540+3*extra == fit["fits"], "真实拟合次数")
    return dict(verified=True, fits=total, units=160, by_method=picked,
                modern_gin_folds=extra, summed_seconds=duration, updates=steps)

def t_quantile():
    """t 分布自由度 9。代换 x=3*tan(u) 后密度正比于 cos(u)^8。"""
    def area(u):
        s = u
        for power in (2, 4, 6, 8):
            s = (math.sin(u)*math.cos(u)**(power-1)+(power-1)*s)/power
        return s
    lo, hi = 0., math.pi/2
    target = area(hi)*.95
    for _ in range(72):
        mid = .5*(lo+hi)
        if area(mid) > target:
            hi = mid
        else:
            lo = mid
    return 3*math.tan(.5*(lo+hi))


def measures(item, n, groups, classes):
    mat = item["confusion"]
    require(len(mat) == classes and all(len(row) == classes and sum(row) > 0 and
            all(isinstance(x, int) and x >= 0 for x in row) for row in mat), "混淆表")
    successes = correct = gtot = rows = 0
    sizes = item["by_size"]
    for size, count, right in sizes:
        require(count % size == 0 and 0 <= right <= count, "组数据")
        rows += count
        successes += right
        gtot += count//size
        correct += Fraction(right, size)
    diag = [mat[i][i] for i in range(classes)]
    require(sum(diag) == successes and sum(map(sum, mat)) == rows == n and groups == gtot,
            "图或组计数")
    balanced = sum(Fraction(100*x, sum(line)) for x, line in zip(diag, mat, strict=True))/classes
    return (Fraction(100*successes, n), balanced, 100*correct/groups)


def compare_values(given, acc, ratio, q):
    center = sum(acc)/10
    variance = sum((d-center)**2 for d in acc)/9
    sd = math.sqrt(variance)
    width = q*math.sqrt(variance*(Fraction(1, 10)+ratio))
    for field, expected in (("sd", sd), ("mean", center), ("low", center-width),
                            ("high", center+width)):
        precise(given[field], float(expected))
    for x, y in zip(given["folds"], acc, strict=True):
        precise(x, float(y))
    signs = [0 if x == 0 else 1 if x > 0 else -1 for x in acc]
    require([given[t] for t in ("wins", "ties", "losses")] ==
            [signs.count(i) for i in (1, 0, -1)], "胜平负")
    return center > width


def check_score(fit, part, result):
    q = t_quantile()
    require(result["diagnostics"] == fit["diagnostics"] and
            len(result["receipts"]) == 20, "训练诊断或计分数")
    notes = {}
    for k, cls in (("rb", 2), ("r5", 5)):
        folds = result["counts"][k]
        given = result["evaluated"][k]
        split = part["datasets"][k]["split"]
        sizes = split["fold_n"]
        ratio = max(Fraction(sizes[j], sum(sizes)-sizes[j]-sizes[(j+1) % 10]) for j in range(10))
        precise(given["ratio_max"], float(ratio))
        require(len(folds) == 10 and all(set(f) == set(METHODS) for f in folds), "计分清单")
        values, ranks = {}, {}
        for name in METHODS:
            seeds = [5310] if name in BASE else list(CONFIRM)
            sub = []
            for f, fold in enumerate(folds):
                require([r["seed"] for r in fold[name]] == seeds, "训练号")
                if name == "gin":
                    selected = fit["datasets"][k][f]["selected"]
                    if selected["gin"] == selected["original"]:
                        require(fold["gin"] == fold["original"], "原选择的评分复用")
                scores = [measures(item, sizes[f], split["fold_groups"][f], cls)
                          for item in fold[name]]
                sub.append([sum(column)/len(seeds) for column in zip(*scores, strict=True)])
            values[name] = dict(zip(METRICS, zip(*sub, strict=True), strict=True))
            row = given["table"][name]
            for term in METRICS:
                precise(row[term], float(sum(values[name][term])/10))
            acc = values[name]["accuracy"]
            precise(row["sd"], stdev(acc))
            for x, y in zip(row["folds"], acc, strict=True):
                precise(x, float(y))
            ranks[name] = sum(acc)/10
        order = sorted(("gin", *RIVALS), key=ranks.get, reverse=True)
        top = [m for m in order if ranks[m] == ranks[order[0]]]
        best_other = [m for m in order if m != "gin" and ranks[m] == max(ranks[r] for r in RIVALS)]
        require(order == given["ordered"] and top == given["winners"]
                and best_other == given["other_best"], "排序或并列")
        spans = []
        for m in (*RIVALS, "original"):
            for term in METRICS:
                v = [x-y for x, y in zip(values["gin"][term], values[m][term], strict=True)]
                positive = compare_values(given["paired"][m][term], v, ratio, q)
                if m != "original" and term == "accuracy" and not positive:
                    spans.append(m)
        limited = [m for m in ("gin", *RIVALS) if fit["diagnostics"][k][m]["limited"]]
        status = "stable"
        if any(ranks[m] > ranks["gin"] for m in RIVALS):
            status = "behind"
        elif any(ranks[m] == ranks["gin"] for m in RIVALS):
            status = "tie"
        elif limited or spans:
            status = "unresolved"
        require(given["limited"] == limited and spans == given["lower_bound_nonpositive"] and
                status == given["status"], "门槛")
        notes[k] = dict(status=status, first=top, best_non_gin=best_other,
                        tuned_rank=1+sum(ranks[r] > ranks["gin"] for r in RIVALS),
                        original_rank_in_place=1+sum(ranks[r] > ranks["original"] for r in RIVALS),
                        ties_with_original=[r for r in RIVALS if ranks[r] == ranks["original"]],
                        paired_series=33, totals=len(folds)*28)
    return dict(verified=True, comparisons=notes, t9=q, tolerance=GAP)


def archive(base, folder, digest, fit, partition, tiny):
    blocks = {}
    for k in ("rb", "r5"):
        block = {}
        for f in range(10):
            for m in NETS+("cpu",):
                name = f"{k}-{f}-{m}"
                block[name] = data_file(base/"fit"/(name+".json"), fit["receipts"][name])
        blocks[k] = block
    details = check_training(fit, partition, blocks, tiny)
    trials = {k: store(folder/("trials-"+k+".json"), rows) for k, rows in blocks.items()}
    return dict(**details, fitted=digest, trials=trials)


def verify_reports(path, fit_sha, pred_sha, score_sha, tiny=False):
    fit = data_file(path/"fitted.json", fit_sha)
    part = data_file(path/"partition.json", None if tiny else SPLIT)
    pred = data_file(path/"predicted.json", pred_sha)
    score = data_file(path/"scored.json", score_sha)
    require(pred["fitted"] == score["fitted"] == fit_sha and score["predicted"] == pred_sha and
            score["trainer"] == pred["trainer"] == fit["commit"] and
            score["predictor"] == pred["commit"] and
            score["lock"] == pred["lock"] == fit["lock"], "版本链")
    require(fit["started"] < fit["closed"] < pred["started"] < pred["closed"] <
            score["started"] < score["closed"], "阶段重叠")
    require(len(pred["docs"]) == len(pred["packets"]) == 40 and
            dict(pred["labels"], **pred["h"]) == fit["sealed"] and
            set(pred["sealed"]) == set(pred["h"]) and
            set(score["sealed"]) == set(pred["labels"]), "封存清单")
    for before, after in ((pred["h"], pred["sealed"]), (pred["labels"], score["sealed"])):
        for name, stats in before.items():
            latter = after[name]
            require(stats[0] == latter[0] and stats[2:] == latter[2:] and stats[-1] == 0
                    and stats[1] <= latter[1], "封存属性")
    return dict(**check_score(fit, part, score), fitted=fit_sha,
                predicted=pred_sha, scored=score_sha)


def location(test):
    original = Path(os.environ["S"])
    require(original.name == "gnntosnn-05c" and original.parent.name == "rank"
            and original.is_absolute() and original.resolve() == original
            and os.environ["CUDA_VISIBLE_DEVICES"] == "" and sys.platform == "linux", "服务器 B CPU")
    if not test:
        return original
    root = original/"tmp"/test/"rank/gnntosnn-05c"
    require(root.resolve() == root and root.parents[2] == original/"tmp" and
            test.startswith("exercise-") and "/" not in test and
            data_file(root/"synthetic.json")["only_synthetic"] is True, "演练路径")
    return root


def main():
    mode, *params = sys.argv[1:]
    require(mode in {"fit", "score", "synthetic"}, "模式")
    test = mode == "synthetic"
    base = location(params[0] if test else "")
    folder = base/"reports"
    sha = sha256(Path(__file__).read_bytes()).hexdigest()
    if test:
        params = [sha256((folder/(s+".json")).read_bytes()).hexdigest()
                  for s in ("fitted", "predicted", "scored")]
    if mode in {"fit", "synthetic"}:
        fit = data_file(folder/"fitted.json", params[0])
        split = data_file(folder/"partition.json", None if test else SPLIT)
        rec = archive(base, folder, params[0], fit, split, test)
        store(folder/"check-fitted.json", dict(**rec, checker=sha, synthetic=test))
    if mode in {"score", "synthetic"}:
        checked = verify_reports(folder, *params, tiny=test)
        store(folder/"check-scored.json", dict(**checked, checker=sha, synthetic=test))
        if test:
            # 排序被改动必须被独立路径拒绝。
            result = data_file(folder/"scored.json")
            result["evaluated"]["rb"]["ordered"].reverse()
            try:
                check_score(fit, split, result)
            except ValueError as err:
                require(str(err) == "排序或并列", "应只由顺序触发")
            else:
                raise ValueError("未拦截改动")
            print("negative-test-passed")


if __name__ == "__main__":
    main()
