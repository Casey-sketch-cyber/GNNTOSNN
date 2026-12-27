"""05a 计分结果的独立复算。

用法：python -I -B replay.py <目录>
只读目录内的 weekly.json 和 results.json，不写文件，不导入项目代码。
点值用有理数精确计算。每次重抽的分子、分母都是整数，每个差值只做一次浮点除法。

退出码：0 全部相符；1 有数值或判定不符；2 输入缺失、格式异常或无法复算。
"""
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import stat
import sys

import numpy as np

# 以下来自锁定方案：模型顺序决定随机数的消耗次序，不能改动。
MODELS = ("gin", "gcn", "sage", "gatv2", "pna", "ginmean", "sets", "gru",
          "transformer", "full", "time", "logit", "constant")
SINGLE = {"logit", "constant"}
GRAPH = ("gcn", "sage", "gatv2", "pna")
RIVALS = tuple(m for m in MODELS if m not in ("gin", "ginmean"))
MEASURES = {"accuracy", "balanced", "auc", "ap", "brier"}
SEED = 51917
DRAWS = 50_000
RUNS = 8
LAST_WEEK = 46          # H 从 2022-01-08 到 2022-12-01（不含），共 327 天
HALF_POINT = Fraction(1, 2)
TOL_SCORE = 1e-12       # 单份成绩，0 到 1
TOL_POINT = 1e-9        # 差值和区间，百分点


class Malformed(Exception):
    """输入不具备复算条件。参数是不含路径的短代码。"""


def need(ok, code):
    if not ok:
        raise Malformed(code)


class Ledger:
    """收集全部不符项，而不是遇到第一项就停。"""

    def __init__(self):
        self.failed = []
        self.checks = 0
        self.worst = {"score": 0.0, "point": 0.0}

    def true(self, ok, code):
        self.checks += 1
        if not ok:
            self.failed.append(code)

    def close(self, mine, theirs, kind, code):
        need(type(theirs) in (int, float) and math.isfinite(theirs), "non_numeric:" + code)
        gap = abs(float(mine) - theirs)
        self.worst[kind] = max(self.worst[kind], gap)
        self.true(gap <= (TOL_SCORE if kind == "score" else TOL_POINT), code)


# ---------- 读取 ----------

def unique_pairs(pairs):
    out = dict(pairs)
    need(len(out) == len(pairs), "duplicate_json_name")
    return out


def no_constant(_):
    raise Malformed("non_finite_json")


def load(folder, name):
    path = folder / name
    need(stat.S_ISREG(path.lstat().st_mode), "not_regular_file")
    raw = path.read_bytes()
    doc = json.loads(raw, object_pairs_hook=unique_pairs, parse_constant=no_constant)
    need(isinstance(doc, dict), "not_an_object")
    return doc, hashlib.sha256(raw).hexdigest()


def int_vector(values, size, code):
    need(isinstance(values, list) and len(values) == size
         and all(type(v) is int and v >= 0 for v in values), code)
    return np.array(values, dtype=np.int64)


def parse_run(row, size, code):
    need(isinstance(row, dict) and
         set(row) == {"metrics", "tp", "tn", "twice", "pos", "neg"}, "fields:" + code)
    out = {k: int_vector(row[k], size, "vector:" + code) for k in ("pos", "neg", "tp", "tn")}
    need(isinstance(row["twice"], list) and len(row["twice"]) == size, "matrix:" + code)
    out["twice"] = np.stack([int_vector(line, size, "matrix:" + code) for line in row["twice"]])
    need(isinstance(row["metrics"], dict) and set(row["metrics"]) == MEASURES, "metrics:" + code)
    out["metrics"] = row["metrics"]
    return out


# ---------- 点值 ----------

def exact_scores(run):
    """返回 accuracy、balanced、auc 的精确有理数。"""
    pos, neg, tp, tn = (sum(run[k].tolist()) for k in ("pos", "neg", "tp", "tn"))
    twice = sum(run["twice"].ravel().tolist())
    return {"accuracy": Fraction(tp + tn, pos + neg),
            "balanced": Fraction(tp * neg + tn * pos, 2 * pos * neg),
            "auc": Fraction(twice, 2 * pos * neg)}


def check_run(run, reference, code, book):
    book.true(np.array_equal(run["pos"], reference["pos"])
              and np.array_equal(run["neg"], reference["neg"]), "week_totals:" + code)
    pos, neg, tp, tn, twice = (run[k] for k in ("pos", "neg", "tp", "tn", "twice"))
    book.true(bool((tp <= pos).all() and (tn <= neg).all()), "hits_exceed_total:" + code)
    # 判正的正样本必高于判负的负样本；判负的正样本必低于判正的负样本。
    # 因此阈值计数给每个周对格子限定了上下界，行列写反通常也会被发现。
    low = 2 * np.outer(tp, tn)
    high = 2 * (np.outer(pos, neg) - np.outer(pos - tp, neg - tn))
    book.true(bool((low <= twice).all() and (twice <= high).all()), "pairs_vs_threshold:" + code)
    exact = exact_scores(run)
    for name, value in exact.items():
        book.close(value, run["metrics"][name], "score", "score:" + code + ":" + name)
    for name in ("ap", "brier"):
        value = run["metrics"][name]
        need(type(value) in (int, float) and math.isfinite(value), "non_numeric:" + code)
        book.true(0 <= value <= 1, "range:" + code + ":" + name)
    return exact


def check_table(model, runs, table, book):
    need(isinstance(table, dict) and set(table) == MEASURES, "table_fields:" + model)
    for name in sorted(MEASURES):
        cell = table[name]
        code = "table:" + model + ":" + name
        need(isinstance(cell, dict) and set(cell) == {"individual", "mean", "sd"}
             and isinstance(cell["individual"], list), "table_cell:" + model)
        values = [run["metrics"][name] for run in runs]
        book.true(cell["individual"] == values, code + ":individual")
        mean = math.fsum(values) / len(values)
        spread = 0.0
        if len(values) > 1:
            spread = math.sqrt(math.fsum((v - mean) ** 2 for v in values) / (len(values) - 1))
        book.close(mean, cell["mean"], "score", code + ":mean")
        book.close(spread, cell["sd"], "score", code + ":sd")


# ---------- 重抽 ----------

def merge_weeks(run, groups, size):
    """按实际周号所属的组相加，不按非空周的排位分组。"""
    out = {}
    for key in ("pos", "neg", "tp", "tn"):
        out[key] = np.array([run[key][groups == g].sum() for g in range(size)], dtype=np.int64)
    out["twice"] = np.array([[run["twice"][np.ix_(groups == a, groups == b)].sum()
                              for b in range(size)] for a in range(size)], dtype=np.int64)
    return out


def tally(index, size):
    out = np.empty((len(index), size), dtype=np.int64)
    for value in range(size):
        out[:, value] = np.count_nonzero(index == value, axis=1)
    return out


def draw_weeks(rng, pos, neg):
    size = len(pos)
    kept = np.zeros((DRAWS, size), dtype=np.int64)
    todo = np.arange(DRAWS)
    redrawn = 0
    while todo.size:
        times = tally(rng.integers(0, size, size=(todo.size, size), dtype=np.int64), size)
        kept[todo] = times
        todo = todo[((times @ pos) == 0) | ((times @ neg) == 0)]
        redrawn += int(todo.size)
    return kept, redrawn


def run_numerators(run, times, pp, nn, primary):
    """两列整数分子：主分类指标、AUROC。分母由 denominators 给出。"""
    hit, reject = times @ run["tp"], times @ run["tn"]
    first = hit + reject if primary == "accuracy" else hit * nn + reject * pp
    pairs = ((times @ run["twice"]) * times).sum(axis=1)
    return np.column_stack((first, pairs))


def denominators(pp, nn, primary):
    both = 2 * pp * nn
    return np.column_stack((pp + nn if primary == "accuracy" else both, both))


def model_numerators(runs, rng, times, pp, nn, primary):
    """八份取和，单份乘八，所以各模型的公共分母都是 8 倍。"""
    if len(runs) == 1:
        return RUNS * run_numerators(runs[0], times, pp, nn, primary)
    chosen = tally(rng.integers(0, RUNS, size=(DRAWS, RUNS), dtype=np.int64), RUNS)
    total = np.zeros((DRAWS, 2), dtype=np.int64)
    for k, run in enumerate(runs):
        total += chosen[:, k, None] * run_numerators(run, times, pp, nn, primary)
    return total


def linear_quantile(ordered, q):
    place = (len(ordered) - 1) * q
    left = math.floor(place)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (place - left) * (ordered[right] - ordered[left])


def interval(delta, values, size):
    data = values.tolist()
    mean = math.fsum(data) / len(data)
    spread = math.sqrt(math.fsum((v - mean) ** 2 for v in data) / (len(data) - 1))
    radius = 2.365 * math.sqrt(8 * size / (7 * (size - 1))) * spread
    data.sort()
    low, high = linear_quantile(data, 0.025), linear_quantile(data, 0.975)
    point = float(delta)
    return low, high, radius, min(low, point - radius), max(high, point + radius)


def replay(name, width, bins, stats, points, primary, report, book):
    need(isinstance(report, dict), "report:" + name)
    group_ids = sorted({week // width for week in bins})
    size = len(group_ids)
    need(size >= 2, "too_few_groups")
    groups = np.array([group_ids.index(week // width) for week in bins], dtype=np.int64)
    if width == 1:
        data = stats
    else:
        data = {m: [merge_weeks(run, groups, size) for run in stats[m]] for m in MODELS}
        book.true(report.get("descriptive_only") is True, name + ":not_marked_descriptive")
    book.true(report.get("week_bins") == group_ids, name + ":week_bins")
    book.true(report.get("seed") == SEED and report.get("draws") == DRAWS, name + ":seed_or_draws")
    contrasts = report.get("contrasts")
    need(isinstance(contrasts, dict) and set(contrasts) == set(MODELS[1:]), "contrasts:" + name)

    pos, neg = data["gin"][0]["pos"], data["gin"][0]["neg"]
    # 保证乘 100 后的整数仍可由双精度精确表示，且不会溢出。
    limit = 100 * 2 * RUNS * (size * int(pos.max())) * (size * int(neg.max()))
    need(limit < 2 ** 53, "integer_range")
    rng = np.random.Generator(np.random.PCG64(SEED))
    times, redrawn = draw_weeks(rng, pos, neg)
    pp, nn = times @ pos, times @ neg
    below = RUNS * denominators(pp, nn, primary)

    metrics = (primary, "auc")
    reference, passed, rows = None, {}, {}
    for model in MODELS:
        above = model_numerators(data[model], rng, times, pp, nn, primary)
        if model == "gin":
            reference = above
            continue
        theirs = contrasts[model]
        need(isinstance(theirs, dict) and set(theirs) == set(metrics), "contrast_metrics:" + name)
        rows[model], verdicts = {}, []
        for column, metric in enumerate(metrics):
            code = name + ":" + model + ":" + metric
            cell = theirs[metric]
            need(isinstance(cell, dict) and set(cell) == {"delta", "percentile", "radius",
                 "envelope", "passed", "reverse"} and all(isinstance(cell[k], list)
                 and len(cell[k]) == 2 for k in ("percentile", "envelope")), "contrast_cell:" + name)
            delta = 100 * (points["gin"][metric] - points[model][metric])
            values = (100 * (reference[:, column] - above[:, column])) / below[:, column]
            low, high, radius, bottom, top = interval(delta, values, size)
            for label, mine, stored in (
                    ("delta", delta, cell["delta"]), ("radius", radius, cell["radius"]),
                    ("p025", low, cell["percentile"][0]), ("p975", high, cell["percentile"][1]),
                    ("bottom", bottom, cell["envelope"][0]), ("top", top, cell["envelope"][1])):
                book.close(mine, stored, "point", code + ":" + label)
            ahead = bool(delta >= HALF_POINT and bottom > 0)
            behind = bool(delta <= -HALF_POINT and top < 0)
            book.true(cell["passed"] is ahead, code + ":passed")
            book.true(cell["reverse"] is behind, code + ":reverse")
            verdicts.append(ahead)
            rows[model][metric] = dict(
                delta=round(float(delta), 6), low=round(bottom, 6), high=round(top, 6),
                passed=ahead, reverse=behind,
                near_edge=bool(abs(float(delta) - 0.5) < 1e-6 or abs(bottom) < 1e-6))
        passed[model] = all(verdicts)
    graph = all(passed[m] for m in GRAPH)
    everyone = all(passed[m] for m in RIVALS)
    book.true(report.get("graph") is graph, name + ":graph_verdict")
    book.true(report.get("all_rivals") is everyone, name + ":all_rivals_verdict")
    return dict(groups=size, redrawn=redrawn, graph=graph, all_rivals=everyone, contrasts=rows)


# ---------- 主流程 ----------

def audit(folder):
    need(folder.is_dir(), "not_a_directory")
    weekly, digest = load(folder, "weekly.json")
    results, _ = load(folder, "results.json")
    book = Ledger()
    book.true(results.get("weekly") == digest, "weekly_digest")

    primary = results.get("primary")
    need(primary in ("accuracy", "balanced"), "primary")
    need(set(weekly) == {"week_bins", "stats"}, "weekly_fields")
    bins = weekly["week_bins"]
    need(isinstance(bins, list) and len(bins) >= 2 and all(type(b) is int for b in bins)
         and all(a < b for a, b in zip(bins, bins[1:]))
         and bins[0] >= 0 and bins[-1] <= LAST_WEEK, "week_bins")
    raw, table = weekly["stats"], results.get("metrics")
    need(isinstance(raw, dict) and set(raw) == set(MODELS), "model_list")
    need(isinstance(table, dict) and set(table) == set(MODELS), "table_list")

    stats = {}
    for model in MODELS:
        need(isinstance(raw[model], list)
             and len(raw[model]) == (1 if model in SINGLE else RUNS), "run_count:" + model)
        stats[model] = [parse_run(row, len(bins), model) for row in raw[model]]
    first = stats["gin"][0]
    positives, negatives = int(first["pos"].sum()), int(first["neg"].sum())
    need(positives > 0 and negatives > 0, "single_class")
    book.true(bool((first["pos"] + first["neg"] > 0).all()), "empty_week_listed")
    book.true(results.get("n") == positives + negatives, "n")
    book.true(results.get("positive") == positives, "positive")

    points = {}
    for model in MODELS:
        # 类别总数不同时点值仍按各自总数计算，不符项由 week_totals 记录。
        need(all(run["pos"].sum() > 0 and run["neg"].sum() > 0 for run in stats[model]),
             "single_class:" + model)
        scores = [check_run(run, first, model + ":" + str(k), book)
                  for k, run in enumerate(stats[model])]
        points[model] = {key: sum(s[key] for s in scores) / len(scores) for key in scores[0]}
        check_table(model, stats[model], table[model], book)

    main = replay("main", 1, bins, stats, points, primary, results.get("main"), book)
    four = replay("sensitivity", 4, bins, stats, points, primary,
                  results.get("sensitivity"), book)

    # 正式的常数对照必须全部同分并全判一类。合成样本可用随机分数，故只报告，不算失败。
    flat = stats["constant"][0]
    constant_ok = bool(
        np.array_equal(flat["twice"], np.outer(flat["pos"], flat["neg"])) and
        ((np.array_equal(flat["tp"], flat["pos"]) and not flat["tn"].any()) or
         (np.array_equal(flat["tn"], flat["neg"]) and not flat["tp"].any())))
    return dict(
        ok=not book.failed, checks=book.checks, failed_count=len(book.failed),
        failed=book.failed[:20], max_score_error=book.worst["score"],
        max_point_error_pp=book.worst["point"], numpy=np.__version__,
        n=positives + negatives, positive=positives, weeks=len(bins), draws=DRAWS,
        primary=primary, constant_is_flat=constant_ok,
        means={m: {k: round(float(points[m][k]), 6) for k in ("accuracy", "balanced", "auc")}
               for m in MODELS},
        main=main, sensitivity_descriptive_only=four)


def run():
    try:
        need(len(sys.argv) == 2, "expected_one_directory")
        report = audit(Path(sys.argv[1]))
        code = 0 if report["ok"] else 1
    except Malformed as problem:
        report, code = dict(ok=False, malformed=str(problem)), 2
    except Exception as problem:  # 系统报错可能带路径，只输出类型。
        report, code = dict(ok=False, malformed=type(problem).__name__), 2
    print(json.dumps(report, indent=1, sort_keys=True, allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(run())
