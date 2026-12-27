"""05a 独立汇总复算脚本（Gemini）。仅依赖标准库与 NumPy，只读 weekly.json 与 results.json。"""
import argparse
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np

SEED = 51917
PRIMARY_CHOICES = ("accuracy", "balanced")
ALL_METRICS = ("accuracy", "balanced", "auc", "ap", "brier")
ORDER = (
    "gin",
    "gcn",
    "sage",
    "gatv2",
    "pna",
    "ginmean",
    "sets",
    "gru",
    "transformer",
    "full",
    "time",
    "logit",
    "constant",
)
FIXED = ("logit", "constant")
GRAPH_RIVALS = ("gcn", "sage", "gatv2", "pna")
ALL_RIVALS = (
    "gcn",
    "sage",
    "gatv2",
    "pna",
    "sets",
    "gru",
    "transformer",
    "full",
    "time",
    "logit",
    "constant",
)
METRIC_TOL = 1e-12
BOOT_TOL_PP = 1e-10
SYMMETRIC_T = 2.365


def check(cond, msg):
    if not cond:
        raise ValueError(msg)


def is_strict_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def is_finite_num(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def load_json(path):
    check(path.is_file(), f"缺少文件: {path.name}")
    raw = path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    return json.loads(raw.decode("utf-8")), digest


def validate_single_models(weekly, results):
    check(isinstance(weekly, dict) and isinstance(results, dict), "JSON 顶层结构非法")
    primary = results.get("primary")
    check(primary in PRIMARY_CHOICES, f"未知主指标: {primary}")
    check(isinstance(results.get("main"), dict) and isinstance(results.get("sensitivity"), dict), "缺少主判或敏感性字段")
    check(results["sensitivity"].get("descriptive_only") is True, "四周敏感性缺少 descriptive_only=True")

    week_bins = weekly.get("week_bins")
    check(isinstance(week_bins, list) and len(week_bins) >= 2, "有效周数不足")
    check(all(is_strict_int(x) and x >= 0 for x in week_bins), "周号须为非负整数")
    check(all(week_bins[i] < week_bins[i + 1] for i in range(len(week_bins) - 1)), "周号未严格递增")
    check(week_bins == results["main"].get("week_bins"), "weekly 与 results 主判周号不一致")

    stats = weekly.get("stats")
    metrics_rep = results.get("metrics")
    check(isinstance(stats, dict) and set(stats) == set(ORDER), "weekly 模型名单不符")
    check(isinstance(metrics_rep, dict) and set(metrics_rep) == set(ORDER), "results 模型名单不符")

    gin_rows = stats["gin"]
    check(isinstance(gin_rows, list) and len(gin_rows) == 8 and isinstance(gin_rows[0], dict), "GIN 周记录缺漏")
    ref_pos = gin_rows[0].get("pos")
    ref_neg = gin_rows[0].get("neg")
    w = len(week_bins)
    check(isinstance(ref_pos, list) and isinstance(ref_neg, list) and len(ref_pos) == len(ref_neg) == w, "正负周计数长度不符")
    check(all(is_strict_int(a) and is_strict_int(b) and a >= 0 and b >= 0 and (a + b) > 0 for a, b in zip(ref_pos, ref_neg)), "周正负计数非法或存在空周")

    total_pos = sum(ref_pos)
    total_neg = sum(ref_neg)
    total_n = total_pos + total_neg
    check(total_pos > 0 and total_neg > 0, "总样本缺少正类或负类")
    check(total_pos * total_neg < (1 << 61), "正负乘积超出 int64 安全范围")
    check(is_strict_int(results.get("n")) and results["n"] == total_n, "样本总数 n 不符")
    check(is_strict_int(results.get("positive")) and results["positive"] == total_pos, "正样本数 positive 不符")

    max_metric_err = 0.0
    model_means = {}

    for model in ORDER:
        expected_k = 1 if model in FIXED else 8
        studies = stats[model]
        check(isinstance(studies, list) and len(studies) == expected_k, f"{model} 实例数量不符")
        rep_model = metrics_rep[model]
        check(isinstance(rep_model, dict) and set(rep_model) == set(ALL_METRICS), f"{model} 指标字段不符")

        per_metric = {m: [] for m in ALL_METRICS}
        for idx, row in enumerate(studies):
            check(isinstance(row, dict), f"{model}[{idx}] 记录非法")
            check(row.get("pos") == ref_pos and row.get("neg") == ref_neg, f"{model}[{idx}] 正负周计数不符")

            tp = row.get("tp")
            tn = row.get("tn")
            twice = row.get("twice")
            check(isinstance(tp, list) and isinstance(tn, list) and len(tp) == len(tn) == w, f"{model}[{idx}] tp/tn 长度不符")
            for i in range(w):
                check(is_strict_int(tp[i]) and 0 <= tp[i] <= ref_pos[i], f"{model}[{idx}] tp[{i}] 越界")
                check(is_strict_int(tn[i]) and 0 <= tn[i] <= ref_neg[i], f"{model}[{idx}] tn[{i}] 越界")

            check(isinstance(twice, list) and len(twice) == w, f"{model}[{idx}] twice 行数不符")
            s_twice = 0
            for i in range(w):
                r_i = twice[i]
                check(isinstance(r_i, list) and len(r_i) == w, f"{model}[{idx}] twice[{i}] 列数不符")
                for j in range(w):
                    val = r_i[j]
                    check(is_strict_int(val) and 0 <= val <= 2 * ref_pos[i] * ref_neg[j], f"{model}[{idx}] twice[{i}][{j}] 越界")
                    s_twice += val

            s_tp = sum(tp)
            s_tn = sum(tn)
            calc = {
                "accuracy": float(Fraction(s_tp + s_tn, total_n)),
                "balanced": float(Fraction(s_tp * total_neg + s_tn * total_pos, 2 * total_pos * total_neg)),
                "auc": float(Fraction(s_twice, 2 * total_pos * total_neg)),
            }

            row_metrics = row.get("metrics")
            check(isinstance(row_metrics, dict) and set(row_metrics) == set(ALL_METRICS), f"{model}[{idx}] metrics 字段不符")
            for m_name, m_val in calc.items():
                reported = row_metrics[m_name]
                check(is_finite_num(reported), f"{model}[{idx}] weekly.{m_name} 非有限")
                err = abs(m_val - float(reported))
                check(err <= METRIC_TOL, f"{model}[{idx}] weekly.{m_name} 差值超限: {err}")
                max_metric_err = max(max_metric_err, err)
                per_metric[m_name].append(m_val)

            for m_name in ("ap", "brier"):
                reported = row_metrics[m_name]
                check(is_finite_num(reported) and -1e-15 <= float(reported) <= 1.0 + 1e-15, f"{model}[{idx}] weekly.{m_name} 越界")
                per_metric[m_name].append(float(reported))

        model_means[model] = {}
        for m_name in ALL_METRICS:
            vals = per_metric[m_name]
            rep_m = rep_model[m_name]
            check(isinstance(rep_m, dict) and set(rep_m) == {"individual", "mean", "sd"}, f"{model}.{m_name} 汇总键不符")
            indiv = rep_m["individual"]
            check(isinstance(indiv, list) and len(indiv) == expected_k, f"{model}.{m_name} individual 长度不符")
            for idx, (mine, theirs) in enumerate(zip(vals, indiv)):
                check(is_finite_num(theirs), f"{model}.{m_name}[{idx}] 非有限")
                err = abs(mine - float(theirs))
                check(err <= METRIC_TOL, f"{model}.{m_name}[{idx}] 与 results 不符: {err}")
                max_metric_err = max(max_metric_err, err)

            mean_val = float(np.mean(np.asarray(vals, dtype=np.float64)))
            sd_val = float(np.std(np.asarray(vals, dtype=np.float64), ddof=1)) if expected_k > 1 else 0.0
            check(is_finite_num(rep_m["mean"]) and is_finite_num(rep_m["sd"]), f"{model}.{m_name} mean/sd 非有限")
            err_mean = abs(mean_val - float(rep_m["mean"]))
            err_sd = abs(sd_val - float(rep_m["sd"]))
            check(err_mean <= METRIC_TOL and err_sd <= METRIC_TOL, f"{model}.{m_name} mean/sd 不符: {err_mean}, {err_sd}")
            max_metric_err = max(max_metric_err, err_mean, err_sd)
            if m_name in ("accuracy", "balanced", "auc"):
                model_means[model][m_name] = round(mean_val, 6)

    return primary, total_pos, total_neg, week_bins, max_metric_err, model_means


def coarsen_four_week(week_bins, stats, total_pos, total_neg):
    bins4 = sorted({wb // 4 for wb in week_bins})
    check(len(bins4) >= 2, "四周聚合后簇数不足 2")
    index_map = {b: idx for idx, b in enumerate(bins4)}
    mat = np.zeros((len(bins4), len(week_bins)), dtype=np.int64)
    for k, wb in enumerate(week_bins):
        mat[index_map[wb // 4], k] = 1

    stats4 = {}
    for model in ORDER:
        rows4 = []
        for row in stats[model]:
            pos4 = (mat @ np.asarray(row["pos"], dtype=np.int64)).tolist()
            neg4 = (mat @ np.asarray(row["neg"], dtype=np.int64)).tolist()
            tp4 = (mat @ np.asarray(row["tp"], dtype=np.int64)).tolist()
            tn4 = (mat @ np.asarray(row["tn"], dtype=np.int64)).tolist()
            twice4 = (mat @ np.asarray(row["twice"], dtype=np.int64) @ mat.T).tolist()
            check(sum(pos4) == total_pos and sum(neg4) == total_neg, "四周聚合正负总数不守恒")
            rows4.append({"pos": pos4, "neg": neg4, "tp": tp4, "tn": tn4, "twice": twice4})
        stats4[model] = rows4
    return bins4, stats4


def draw_week_counts(rng, draws, pos_arr, neg_arr):
    w = len(pos_arr)
    counts = np.zeros((draws, w), dtype=np.int64)
    pending = np.arange(draws, dtype=np.int64)
    while pending.size > 0:
        m = int(pending.size)
        sampled = rng.integers(w, size=(m, w), dtype=np.int64)
        flat = (sampled + np.arange(m, dtype=np.int64)[:, None] * w).ravel()
        rows = np.bincount(flat, minlength=m * w).reshape(m, w)
        counts[pending] = rows
        bad = (rows @ pos_arr == 0) | (rows @ neg_arr == 0)
        pending = pending[bad]
    return counts.astype(np.float64)


def study_bootstrap_vectors(row, weights, pp, nn, primary):
    twice_f = np.asarray(row["twice"], dtype=np.float64)
    tp_f = np.asarray(row["tp"], dtype=np.float64)
    tn_f = np.asarray(row["tn"], dtype=np.float64)
    auc_vec = ((weights @ twice_f) * weights).sum(axis=1) / (2.0 * pp * nn)
    tp_b = weights @ tp_f
    tn_b = weights @ tn_f
    if primary == "accuracy":
        cls_vec = (tp_b + tn_b) / (pp + nn)
    else:
        cls_vec = 0.5 * (tp_b / pp + tn_b / nn)
    return cls_vec, auc_vec


def exact_delta_pp(gin_studies, rival_studies, key, total_pos, total_neg):
    total_n = total_pos + total_neg

    def row_fraction(row):
        if key == "auc":
            return Fraction(sum(sum(r) for r in row["twice"]), 2 * total_pos * total_neg)
        s_tp = sum(row["tp"])
        s_tn = sum(row["tn"])
        if key == "accuracy":
            return Fraction(s_tp + s_tn, total_n)
        return Fraction(s_tp * total_neg + s_tn * total_pos, 2 * total_pos * total_neg)

    mean_gin = sum((row_fraction(r) for r in gin_studies), Fraction(0)) / len(gin_studies)
    mean_rival = sum((row_fraction(r) for r in rival_studies), Fraction(0)) / len(rival_studies)
    return float((mean_gin - mean_rival) * 100)


def replay_bootstrap(stats, week_bins, block, primary, total_pos, total_neg, include_contrasts):
    check(block.get("week_bins") == week_bins, "重抽块周号不符")
    check(is_strict_int(block.get("seed")) and block.get("seed") == SEED, f"随机种子非 {SEED}")
    draws = block.get("draws")
    check(is_strict_int(draws) and draws >= 2, "重抽次数非法")
    contrasts_rep = block.get("contrasts")
    check(isinstance(contrasts_rep, dict) and set(contrasts_rep) == set(ORDER) - {"gin"}, "对比模型名单不符")

    pos_arr = np.asarray(stats["gin"][0]["pos"], dtype=np.int64)
    neg_arr = np.asarray(stats["gin"][0]["neg"], dtype=np.int64)
    w = len(week_bins)

    rng = np.random.Generator(np.random.PCG64(SEED))
    weights = draw_week_counts(rng, draws, pos_arr, neg_arr)
    pp = weights @ pos_arr.astype(np.float64)
    nn = weights @ neg_arr.astype(np.float64)
    check(bool(np.all(pp > 0.0) and np.all(nn > 0.0)), "重抽权重出现单一类别")

    scale_factor = SYMMETRIC_T * math.sqrt(8.0 / 7.0) * math.sqrt(w / (w - 1.0))
    max_err_pp = 0.0
    gin_cls = None
    gin_auc = None
    model_passed = {}
    contrasts_out = {}

    for name in ORDER:
        studies = stats[name]
        if name in FIXED:
            cls_vec, auc_vec = study_bootstrap_vectors(studies[0], weights, pp, nn, primary)
        else:
            pick = rng.integers(8, size=(draws, 8), dtype=np.int64)
            flat = (pick + np.arange(draws, dtype=np.int64)[:, None] * 8).ravel()
            mult = np.bincount(flat, minlength=draws * 8).reshape(draws, 8).astype(np.float64)
            cls_vec = np.zeros(draws, dtype=np.float64)
            auc_vec = np.zeros(draws, dtype=np.float64)
            for idx, row in enumerate(studies):
                c_i, a_i = study_bootstrap_vectors(row, weights, pp, nn, primary)
                cls_vec += mult[:, idx] * c_i
                auc_vec += mult[:, idx] * a_i
            cls_vec /= 8.0
            auc_vec /= 8.0

        if name == "gin":
            gin_cls, gin_auc = cls_vec, auc_vec
            continue

        rep_model = contrasts_rep[name]
        check(isinstance(rep_model, dict) and set(rep_model) == {primary, "auc"}, f"{name} 对比指标集不符")
        both_passed = True
        if include_contrasts:
            contrasts_out[name] = {}

        for key, g_vec, r_vec in ((primary, gin_cls, cls_vec), ("auc", gin_auc, auc_vec)):
            delta = exact_delta_pp(stats["gin"], studies, key, total_pos, total_neg)
            diff = 100.0 * (g_vec - r_vec)
            q_lo, q_hi = np.quantile(diff, [0.025, 0.975], method="linear")
            q_lo, q_hi = float(q_lo), float(q_hi)
            radius = scale_factor * float(np.std(diff, ddof=1))
            env_lo = min(q_lo, delta - radius)
            env_hi = max(q_hi, delta + radius)
            passed = bool(delta >= 0.5 and env_lo > 0.0)
            reverse = bool(delta <= -0.5 and env_hi < 0.0)

            rep = rep_model[key]
            check(isinstance(rep, dict), f"{name}.{key} 对比结构非法")
            check(isinstance(rep.get("percentile"), list) and len(rep["percentile"]) == 2, f"{name}.{key} 分位区间非法")
            check(isinstance(rep.get("envelope"), list) and len(rep["envelope"]) == 2, f"{name}.{key} 外包络非法")

            pairs = (
                ("delta", delta, rep.get("delta")),
                ("percentile[0]", q_lo, rep["percentile"][0]),
                ("percentile[1]", q_hi, rep["percentile"][1]),
                ("radius", radius, rep.get("radius")),
                ("envelope[0]", env_lo, rep["envelope"][0]),
                ("envelope[1]", env_hi, rep["envelope"][1]),
            )
            for field, mine, theirs in pairs:
                check(is_finite_num(theirs), f"{name}.{key}.{field} 非有限")
                err = abs(mine - float(theirs))
                check(err <= BOOT_TOL_PP, f"{name}.{key}.{field} 偏差超限: {err}")
                max_err_pp = max(max_err_pp, err)

            check(isinstance(rep.get("passed"), bool) and rep["passed"] == passed, f"{name}.{key} passed 判定不符")
            check(isinstance(rep.get("reverse"), bool) and rep["reverse"] == reverse, f"{name}.{key} reverse 判定不符")
            both_passed = both_passed and passed
            if include_contrasts:
                contrasts_out[name][key] = {
                    "delta_pp": round(delta, 6),
                    "envelope_pp": [round(env_lo, 6), round(env_hi, 6)],
                    "passed": passed,
                    "reverse": reverse,
                }

        model_passed[name] = both_passed

    graph_ok = all(model_passed[m] for m in GRAPH_RIVALS)
    all_rivals_ok = all(model_passed[m] for m in ALL_RIVALS)
    check(isinstance(block.get("graph"), bool) and block["graph"] == graph_ok, "四图组结论不符")
    check(isinstance(block.get("all_rivals"), bool) and block["all_rivals"] == all_rivals_ok, "十一对手组结论不符")

    summary = {
        "weeks": w,
        "draws": draws,
        "graph": graph_ok,
        "all_rivals": all_rivals_ok,
        "ginmean_passed": model_passed["ginmean"],
        "passed_graph_count": sum(1 for m in GRAPH_RIVALS if model_passed[m]),
        "passed_all_rivals_count": sum(1 for m in ALL_RIVALS if model_passed[m]),
        "max_err_pp": max_err_pp,
    }
    if include_contrasts:
        summary["contrasts"] = contrasts_out
    return summary


def audit_dir(folder):
    check(folder.is_dir(), f"目录不存在: {folder}")
    weekly, weekly_sha = load_json(folder / "weekly.json")
    results, results_sha = load_json(folder / "results.json")

    weekly_sha_verified = False
    if "weekly" in results:
        check(results["weekly"] == weekly_sha, "results.json 记录的 weekly SHA256 不符")
        weekly_sha_verified = True

    primary, total_pos, total_neg, week_bins, max_metric_err, model_means = validate_single_models(weekly, results)
    main_summary = replay_bootstrap(
        weekly["stats"], week_bins, results["main"], primary, total_pos, total_neg, include_contrasts=True
    )

    bins4, stats4 = coarsen_four_week(week_bins, weekly["stats"], total_pos, total_neg)
    sens_summary = replay_bootstrap(
        stats4, bins4, results["sensitivity"], primary, total_pos, total_neg, include_contrasts=False
    )
    sens_summary["descriptive_only"] = True
    check(main_summary["draws"] == sens_summary["draws"], "主判与敏感性重抽次数不一致")

    return {
        "ok": True,
        "primary": primary,
        "n": total_pos + total_neg,
        "positive": total_pos,
        "weekly_sha256": weekly_sha,
        "weekly_sha_verified": weekly_sha_verified,
        "results_sha256": results_sha,
        "draws": main_summary["draws"],
        "draws_is_50000": main_summary["draws"] == 50000,
        "max_metric_err": max_metric_err,
        "model_means": model_means,
        "main": main_summary,
        "sensitivity": sens_summary,
    }


def main():
    parser = argparse.ArgumentParser(description="05a 独立周汇总复算核查")
    parser.add_argument("directory", type=Path, help="仅包含 weekly.json 与 results.json 的目录")
    args = parser.parse_args()
    try:
        report = audit_dir(args.directory)
    except Exception as exc:
        err_doc = {"ok": False, "error": str(exc)}
        print(json.dumps(err_doc, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))
        sys.exit(1)
    print(json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
