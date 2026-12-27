"""不访问文件的计分逻辑。先在每折内平均初始化，再用十个配对折差。"""
from fractions import Fraction
from math import sqrt

import numpy as np
from scipy.stats import t

from countgin.base import need
from countgin.metrics import rates
from .recipes import ALL, CLASSIC, REPEATS, RIVALS, SCREEN

METRICS = ("accuracy", "balanced", "group")


def validate(predictions, n, nc):
    need(set(predictions) == set(ALL), "参赛名单")
    for m in ALL:
        rows = predictions[m]
        need(rows.dtype == np.int16 and rows.shape == (1 if m in CLASSIC else 3, n)
             and rows.min() >= 0 and rows.max() < nc, "预测维数或类别范围")


def grouped(y, g, predictions, nc):
    n = len(y)
    need(y.shape == g.shape == (n,) and np.array_equal(np.unique(y), np.arange(nc)),
         "类别或签名不全")
    validate(predictions, n, nc)
    _, index, counts = np.unique(g, return_inverse=True, return_counts=True)
    lengths = counts[index]
    out = {}
    for m in ALL:
        seeds = (SCREEN,) if m in CLASSIC else REPEATS
        records = []
        for seed, pred in zip(seeds, predictions[m], strict=True):
            hits = pred == y
            matrix = np.bincount(y*nc+pred, minlength=nc*nc).reshape(nc, nc)
            by_size = [[int(k), int((lengths == k).sum()), int(hits[lengths == k].sum())]
                       for k in np.unique(lengths)]
            need(matrix.trace() == hits.sum() == sum(x[2] for x in by_size) and
                 sum(n//s for s, n, _ in by_size) == len(counts), "混淆计数或签名")
            records.append(dict(seed=seed, confusion=matrix.tolist(), by_size=by_size))
        out[m] = records
    return out


def average(rows):
    return sum(rows)/len(rows)


def band(delta, ratio):
    center = average(delta)
    spread = float(np.std(np.asarray(delta, np.float64), ddof=1))
    half = float(t.ppf(.975, 9))*sqrt(.1+float(ratio))*spread
    return dict(mean=float(center), low=float(center)-half, high=float(center)+half, sd=spread,
                wins=sum(x > 0 for x in delta), ties=sum(x == 0 for x in delta),
                losses=sum(x < 0 for x in delta), folds=list(map(float, delta)))


def evaluate(folds, train, diagnosis):
    need(len(folds) == len(train) == 10 and set(diagnosis) == set(ALL), "折或模型不全")
    ratio = max(Fraction(row["n"], row["nt"]) for row in train)
    values, table = {}, {}
    for m in ALL:
        pairs = [[rates(row) for row in fold[m]] for fold in folds]
        per_metric = {metric: [average([p[metric] for p in fold]) for fold in pairs]
                      for metric in METRICS}
        values[m] = per_metric
        means = {metric: float(average(v)) for metric, v in per_metric.items()}
        table[m] = dict(**means, sd=float(np.std(np.asarray(per_metric["accuracy"], np.float64),
                                               ddof=1)), folds=list(map(float, per_metric["accuracy"])))
    ordered = sorted(("gin", *RIVALS), key=lambda k: -average(values[k]["accuracy"]))
    top = [k for k in ordered if average(values[k]["accuracy"]) ==
           average(values[ordered[0]]["accuracy"])]
    enemies = [k for k in ordered if k != "gin"]
    competitor = [k for k in enemies if average(values[k]["accuracy"]) ==
                  average(values[enemies[0]]["accuracy"])]
    paired = {}
    for other in (*RIVALS, "original"):
        paired[other] = {}
        for metric in METRICS:
            delta = [u-v for u, v in zip(values["gin"][metric], values[other][metric], strict=True)]
            paired[other][metric] = band(delta, ratio)
    invalid = [m for m in ("gin", *RIVALS) if diagnosis[m]["limited"]]
    uncertain = [m for m in RIVALS if paired[m]["accuracy"]["low"] <= 0]
    status = ("behind" if "gin" not in top else "tie" if len(top) > 1 else
              "unresolved" if uncertain or invalid else "stable")
    return dict(status=status, winners=top, other_best=competitor, ratio_max=float(ratio),
                table=table, ordered=ordered, paired=paired, limited=invalid,
                lower_bound_nonpositive=uncertain)
