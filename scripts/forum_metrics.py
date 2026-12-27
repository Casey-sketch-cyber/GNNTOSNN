"""05a 一次验证选阈值，留出按文章周和训练编号交叉重算。无模型依赖。"""
import math

import numpy as np
from scipy.stats import rankdata

from forum_archive import require

SEED = 51917
DRAWS = 50_000
END = float(np.nextafter(1., 2.))
PRIMARY = ("accuracy", "balanced")
MEASURES = (*PRIMARY, "auc", "ap", "brier")
ORDER = ("gin", "gcn", "sage", "gatv2", "pna", "ginmean", "sets", "gru", "transformer",
         "full", "time", "logit", "constant")
FIXED = ("logit", "constant")
GRAPH = ORDER[1:5]
RIVALS = GRAPH+ORDER[6:]


def valid(y, p):
    require(p.shape == y.shape and p.ndim == 1 and np.isin(y, [0, 1]).all()
            and (p >= 0.).all() and (p <= 1.).all(), "概率、标签或长度不符")
    pos = int(y.sum())
    require(0 < pos < y.size, "无法比较单一类别")
    return pos, len(y)-pos


def auc(y, p):
    pos, neg = valid(y, p)
    ranks = rankdata(p, method="average")
    return float((ranks[y == 1].sum()-pos*(pos+1)/2)/(pos*neg))


def threshold(y, p, primary, constant=False):
    """预测概率 >= 边界。以整数分子破除平衡准确率的浮点舍入歧义。"""
    pos, neg = valid(y, p)
    require(primary in PRIMARY, "未知主指标")
    if constant:
        require(p.max() == p.min(), "常数组不恒定")
        return 0. if pos >= neg else END
    u, ix = np.unique(p.astype(np.float64), return_inverse=True)
    count = np.bincount(ix)
    hits = np.bincount(ix[y == 1], minlength=len(u))
    tp = pos-np.r_[0, np.cumsum(hits)]
    tn = np.r_[0, np.cumsum(count-hits)]
    score = tp+tn if primary == "accuracy" else tp*neg+tn*pos
    # 相邻浮点数之间没有其他浮点数时，取右端，保持 >= 的分组。
    mid = u[:-1]+(u[1:]-u[:-1])*.5
    t = np.r_[0., np.where(mid > u[:-1], mid, u[1:]), END]
    k = np.flatnonzero(score == score.max())
    return float(t[k[np.argmin(abs(t[k]-.5))]])


def average_precision(y, p):
    """相同分数整组纳入，不对相邻召回率之间的精确率做插值。"""
    order = np.argsort(-p, kind="stable")
    end = np.flatnonzero(np.r_[p[order][:-1] != p[order][1:], True])
    tp = np.cumsum(y[order], dtype=np.int64)[end]
    delta = np.diff(np.r_[0, tp])
    return float((delta*(tp/(end+1))).sum()/tp[-1])


def clusters(weeks, width):
    require(np.issubdtype(weeks.dtype, np.integer) and weeks.ndim == 1 and (weeks >= 0).all()
            and width in (1, 4), "周标记不符")
    bins, index = np.unique(weeks//width, return_inverse=True)
    require(len(bins) > 1, "簇数不足")
    return bins.astype(int).tolist(), index


def aggregate(y, p, t, ix):
    """按正样本簇 i，负样本簇 j 存储两倍的一致对数，平分计一。"""
    pos, neg = valid(y, p)
    require(0 <= t <= END and len(ix) == len(y), "阈值或簇长度错误")
    w = int(ix.max())+1
    pred = p >= t
    a, b = y == 1, y == 0
    def count(mask):
        return np.bincount(ix[mask], minlength=w)

    ca, cb, tp, tn = count(a), count(b), count(a & pred), count(b & ~pred)
    positive, pi = p[a], ix[a]
    q = np.zeros((w, w), dtype=np.int64)
    for j in range(w):
        negative = np.sort(p[b & (ix == j)])
        n2 = np.searchsorted(negative, positive, side="left")+np.searchsorted(negative, positive, side="right")
        q[:, j] = np.bincount(pi, weights=n2, minlength=w).astype(np.int64)
    metrics = dict(accuracy=float(tp.sum()+tn.sum())/len(y),
                   balanced=(float(tp.sum())/pos+float(tn.sum())/neg)/2,
                   auc=float(q.sum())/(2*pos*neg),
                   ap=average_precision(y, p), brier=float(np.mean((p.astype(float)-y)**2)))
    require(metrics["auc"] == auc(y, p), "排序与簇对计分不符")
    return dict(metrics=metrics, tp=tp.tolist(), tn=tn.tolist(), twice=q.tolist(),
                pos=ca.tolist(), neg=cb.tolist())


def weeks_draws(rng, draws, pos, neg):
    w = len(pos)
    require(len(neg) == w and w > 1 and min(sum(pos), sum(neg)) > 0, "簇或类别不足")
    weights = np.zeros((draws, w), dtype=np.float64)
    retry = np.arange(draws)
    while retry.size:
        which = rng.integers(w, size=(len(retry), w), dtype=np.int64)
        idx = which+np.arange(len(retry))[:, None]*w
        rows = np.bincount(idx.ravel(), minlength=len(retry)*w).reshape(-1, w)
        weights[retry] = rows
        retry = retry[(rows@pos == 0) | (rows@neg == 0)]
    return weights


def weighted(row, weights, pp, nn, primary):
    """每次重抽在重复后的整组样本上重算指标。不能平均单周 AUROC。"""
    cum = weights@np.asarray(row["twice"], dtype=float)
    au = np.einsum("bi,bi->b", cum, weights)/(2*pp*nn)
    t, f = weights@row["tp"], weights@row["tn"]
    score = (t+f)/(pp+nn) if primary == "accuracy" else (t/pp+f/nn)/2
    return np.column_stack((score, au))


def draw_model(rows, rng, weights, pp, nn, primary):
    draws = len(pp)
    require(len(rows) in (1, 8), "须为八个确认编号或确定性对照")
    if len(rows) == 1:
        return weighted(rows[0], weights, pp, nn, primary)
    pick = rng.integers(8, size=(draws, 8), dtype=np.int64)
    times = np.bincount((np.arange(draws)[:, None]*8+pick).ravel(), minlength=draws*8).reshape(draws, 8)
    ans = np.zeros((draws, 2))
    for i, row in enumerate(rows):
        ans += times[:, i, None]*weighted(row, weights, pp, nn, primary)
    return ans/8


def bounds(delta, x, w):
    lo, hi = np.quantile(x, [.025, .975], method="linear")
    err = 2.365*math.sqrt(8/7)*math.sqrt(w/(w-1))*float(x.std(ddof=1))
    bot, top = min(float(lo), delta-err), max(float(hi), delta+err)
    return dict(delta=delta, percentile=[float(lo), float(hi)], radius=err, envelope=[bot, top],
                passed=bool(delta >= .5 and bot > 0), reverse=bool(delta <= -.5 and top < 0))


def scaled_delta(a, b, key):
    """使用相同的整数分母，避免恰为 0.50 点时两次浮点均值相减的误差。"""
    n, m = sum(a[0]["pos"]), sum(a[0]["neg"])
    def num(row):
        tp, tn = sum(row["tp"]), sum(row["tn"])
        if key == "auc":
            return sum(map(sum, row["twice"]))
        if key == "accuracy":
            return tp+tn
        return tp*m+tn*n
    d = n+m if key == "accuracy" else 2*n*m
    return 100*(sum(map(num, a))*len(b)-sum(map(num, b))*len(a))/(len(a)*len(b)*d)


def bootstrap(stats, primary, draws=DRAWS):
    require(primary in PRIMARY and set(stats) == set(ORDER), "名单不一致")
    ref = stats["gin"][0]
    pos, neg = ref["pos"], ref["neg"]
    w = len(pos)
    rng = np.random.Generator(np.random.PCG64(SEED))
    weights = weeks_draws(rng, draws, np.array(pos), np.array(neg))
    pp, nn = weights@pos, weights@neg
    require(np.all(pp > 0) and np.all(nn > 0), "出现单类抽样")
    out = {}
    for name in ORDER:
        studies = stats[name]
        require(len(studies) == (1 if name in FIXED else 8) and
                all(q["pos"] == pos and q["neg"] == neg for q in studies), "周索引或训练编号缺漏")
        sims = draw_model(studies, rng, weights, pp, nn, primary)
        if name == "gin":
            gin = sims
            continue
        out[name] = {}
        for j, key in enumerate((primary, "auc")):
            d = scaled_delta(stats["gin"], studies, key)
            out[name][key] = bounds(d, 100*(gin[:, j]-sims[:, j]), w)
    passed = {k: all(r["passed"] for r in v.values()) for k, v in out.items()}
    return dict(contrasts=out, graph=all(passed[k] for k in GRAPH),
                all_rivals=all(passed[k] for k in RIVALS), draws=draws, seed=SEED)


def score_all(y, weeks, by_model, primary, draws=DRAWS):
    require(len(y) == len(weeks) and set(by_model) == set(ORDER), "预测名单或长度错误")
    result = {"primary": primary, "n": len(y), "positive": int(y.sum())}
    for width, name in ((1, "main"), (4, "sensitivity")):
        ids, ix = clusters(weeks, width)
        stats = {}
        for model in ORDER:
            stats[model] = [aggregate(y, p, t, ix) for p, t in by_model[model]]
        res = bootstrap(stats, primary, draws)
        res["week_bins"] = ids
        if width == 1:
            result["metrics"] = {}
            for model in ORDER:
                perf = {}
                for metric in MEASURES:
                    values = [v["metrics"][metric] for v in stats[model]]
                    perf[metric] = dict(individual=values, mean=float(np.mean(values)),
                                        sd=float(np.std(values, ddof=1)) if len(values) > 1 else 0.)
                result["metrics"][model] = perf
            # 主聚合的整数周对矩阵即可交叉核对四周组，不重复输出行级记录。
            weekly = dict(week_bins=ids, stats=stats)
        else:
            for method in ORDER:
                for k, row in enumerate(stats[method]):
                    require(row["metrics"] == weekly["stats"][method][k]["metrics"], "四周口径改变原始点值")
            res["descriptive_only"] = True
        result[name] = res
    return result, weekly
