"""04e 的精度分析。输入为已封存的一次性逐图对错，未读取任何模型或图。"""
from math import sqrt

import numpy as np
from scipy.stats import t

DRAWS = 20_000
LEVELS = (.95, .975)


def welch(s, a):
    if min(len(s), len(a)) < 2:
        raise ValueError("每边至少两个独立训练")
    diff = float(s.mean() - a.mean())
    x, y = s.var(ddof=1)/len(s), a.var(ddof=1)/len(a)
    if x + y == 0:
        return {str(p): [diff, diff] for p in LEVELS}
    df = (x+y)**2 / (x*x/(len(s)-1) + y*y/(len(a)-1))
    result = {}
    for p in LEVELS:
        half = float(t.ppf((1+p)/2, df) * sqrt(x+y))
        result[str(p)] = [diff-half, diff+half]
    return result


def cross(snn, ann, seed, draws=DRAWS):
    """两侧训练独立抽。两模型及每次重复中的所有训练共用图片下标。"""
    if snn.shape != ann.shape or snn.ndim != 2 or len(snn) < 2:
        raise ValueError("需要等训练次数、同序的逐图对错")
    n, m = snn.shape
    rng = np.random.Generator(np.random.PCG64(seed))
    values = np.empty(draws)
    joint = np.concatenate((snn, -ann.astype(np.int16))).astype(np.int16)
    for first in range(0, draws, 100):
        howmany = min(100, draws-first)
        samples = rng.integers(0, n, size=(howmany, 2, n))
        offset = np.arange(howmany*2).reshape(howmany, 2, 1) * n
        weights = np.bincount((samples+offset).ravel(), minlength=howmany*2*n)
        diff = weights.reshape(howmany, 2*n).astype(np.int16) @ joint
        columns = rng.integers(0, m, size=(howmany, m), dtype=np.int32)
        sums = np.take_along_axis(diff, columns, axis=1).sum(axis=1)
        values[first:first+howmany] = 100 * sums/(n*m)
    return {str(p): np.quantile(values, [(1-p)/2, (1+p)/2], method="linear").tolist()
            for p in LEVELS}


def verdict(diff, limits):
    if diff >= 1 and all(interval[0] > 0 for interval in limits):
        return "snn"
    if diff <= -1 and all(interval[1] < 0 for interval in limits):
        return "ann"
    return "unresolved"


def compare(snn, ann, seed):
    if (snn.shape != ann.shape or snn.ndim != 2 or snn.shape[1] != 10_000
            or not all(np.isin(x, [0, 1]).all() for x in (snn, ann))):
        raise ValueError("需要同序的一万张二值结果")
    s, a = snn.sum(axis=1)/100, ann.sum(axis=1)/100
    diff = (int(snn.sum()) - int(ann.sum())) / (100 * len(s))
    w, b = welch(s, a), cross(snn, ann, seed)
    return dict(delta_pp=diff, welch=w, crossed=b, rng=seed, draws=DRAWS,
                verdict=verdict(diff, [w["0.975"], b["0.975"]]))


def common_budget(snn, ann):
    """每个候选为 (估计训练秒数, 首次最优验证百分数)。非自适应预算敏感性。"""
    budget = min(sum(item[0] for item in table) for table in (snn, ann))
    rng = np.random.Generator(np.random.PCG64(214))
    report = {"seconds": budget}
    for label, table in (("snn", snn), ("ann", ann)):
        values = np.asarray(table, dtype=float)
        if (not np.isfinite(values).all() or np.any(values[:, 0] <= 0)
                or np.any((values[:, 1] < 0) | (values[:, 1] > 100))):
            raise ValueError("预算或验证得分无效")
        orders = rng.permuted(np.tile(np.arange(len(table)), (10_000, 1)), axis=1)
        ordered = values[orders]
        allowed = np.cumsum(ordered[:, :, 0], axis=1) <= budget + 1e-9
        best = np.where(allowed, ordered[:, :, 1], -1.).max(axis=1)
        scores = best[best >= 0]
        report[label] = dict(empty=int(np.sum(best < 0)),
                             mean_trials=float(allowed.sum(axis=1).mean()),
                             mean=float(scores.mean()) if len(scores) else None,
                             quantiles=np.quantile(scores, [.025, .5, .975]).tolist()
                             if len(scores) else None)
    return report
