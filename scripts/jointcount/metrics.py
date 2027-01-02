"""不接触真实图、预测类别或配对表。从匿名的配对正确位得到所有单图与整对统计。"""
from itertools import product
import math

import numpy as np
from scipy.stats import t as student

from synrace.common import NEURAL, check, count
from synrace.metrics import holm
from .spec import ALL, HELD, TASKS

SIZES = {"small": tuple(range(8)), "full": (8,)}
GINS, RIVALS = ALL[:2], ALL[2:]


def decode(value):
    check(len(value) == 128 and bytes.fromhex(value).hex() == value, "noncanonical bit string")
    return np.unpackbits(np.frombuffer(bytes.fromhex(value), dtype=np.uint8),
                         bitorder="little").reshape(256, 2)


def pack(raw, task, split, size, alg):
    blocks = []
    for b in SIZES[size]:
        suffixes = [f"c{i}" for i in range(count(b))] if alg in NEURAL else ["fixed"]
        blocks.append([decode(raw[f"{task}-{b}/{alg}/{run}"][split]) for run in suffixes])
    hits = np.asarray(blocks)
    single, both = hits.mean(-1), hits.min(-1)
    check(np.allclose(both, hits.prod(-1)), "pair metric")
    if alg in ("svm", "tree"):
        check((single == .5).all(), "negative control")
    matrix = (single.mean(axis=1) if size == "small" else
              np.broadcast_to(single[0], (5, 256)))
    def four(x):
        return x.reshape(-1, 4, 64).mean((0, 2)).tolist()
    def two(x):
        return [float(x[..., :128].mean()), float(x[..., 128:].mean())]
    entry = dict(accuracy=float(single.mean()), pair=float(both.mean()),
                 one_right=float((single == .5).mean()), both_wrong=float((single == 0).mean()),
                 by_model=single.mean(-1).tolist(), pair_by_model=both.mean(-1).tolist(),
                 by_stratum=four(single), pair_by_stratum=four(both),
                 by_margin=two(single), pair_by_margin=two(both))
    check(np.isclose(entry["accuracy"], matrix.mean()), "estimator")
    return entry, matrix


def contrast(x, y):
    # 训练抽样 / 初始化与图对两种不确定性。按四种变体分层，每种 64 对。
    d = x-y
    n = len(d)
    check(x.shape == y.shape == (n, 256) and n in (5, 8), "paired comparison")
    rows, cols = d.mean(1), d.mean(0).reshape(4, 64)
    u = float(rows.var(ddof=1)/n)
    v = float(cols.var(axis=1, ddof=1).sum()/(16*64))
    se = max(math.sqrt(u+v), 1/512)
    df = (u+v)**2/(u*u/(n-1)+v*v/252) if u+v > 0 else float(n-1)
    delta = float(d.mean())
    half = float(student.ppf(.975, df))*se
    return dict(gap=delta, lower=delta-half, upper=delta+half, p=float(student.sf(delta/se, df)),
                training_variance=u, sample_variance=v, df=df, se=se, per_row=rows.tolist())


def compute(raw, flags):
    check(len(raw) == 648 and all(set(p) == set(HELD) for p in raw.values()), "all models")
    cells, claims, probabilities = {}, {}, {}
    for task, size, split in product(TASKS, SIZES, HELD):
        name = f"{task}/{size}/{split}"
        entries, matrices = {}, {}
        for alg in ALL:
            entries[alg], matrices[alg] = pack(raw, task, split, size, alg)
            entries[alg]["limited"] = flags[f"{task}/{size}"][alg]["limited"]
        order = sorted(ALL, key=lambda a: -entries[a]["accuracy"])
        for alg in ALL:
            entries[alg]["rank"] = 1+sum(entries[a]["accuracy"] > entries[alg]["accuracy"]
                                          for a in ALL)
        cells[name] = dict(results=entries, first=[a for a in order if entries[a]["rank"] == 1],
                           top_non_gin=[a for a in order if a in RIVALS and
                                        entries[a]["accuracy"] == max(entries[k]["accuracy"]
                                                                      for k in RIVALS)],
                           order=order, gin0_minus_gineps=contrast(matrices["gin0"], matrices["gineps"]))
        for gin in GINS:
            key = name+"/"+gin
            tests = {}
            for other in RIVALS:
                row = contrast(matrices[gin], matrices[other])
                row["pair_gap"] = entries[gin]["pair"]-entries[other]["pair"]
                tests[other] = row
            probabilities[key] = max(r["p"] for r in tests.values())
            claims[key] = dict(tests=tests, p=probabilities[key],
                               min_gap=min(r["gap"] for r in tests.values()),
                               min_pair_gap=min(r["pair_gap"] for r in tests.values()),
                               min_lower=min(r["lower"] for r in tests.values()),
                               restricted=[a for a in (gin, *RIVALS) if entries[a]["limited"]])
    adjusted = holm(probabilities)
    for name, row in claims.items():
        row["holm"] = adjusted[name]
        gates = {"gap": row["min_gap"] >= .02, "whole": row["min_pair_gap"] > 0,
                 "interval": row["min_lower"] > 0, "holm": row["holm"] <= .05,
                 "unrestricted": not row["restricted"]}
        row["passes"] = all(gates.values())
        row["failed"] = [k for k, v in gates.items() if not v]
    check(len(cells) == 24 and len(claims) == 48, "coverage")
    totals = {a: dict(first=sum(a in c["first"] for c in cells.values()),
                      sole=sum(c["first"] == [a] for c in cells.values())) for a in ALL}
    return dict(cells=cells, claims=claims, totals=totals,
                passed=[k for k, c in claims.items() if c["passes"]])


def tuning(records):
    """原色和加度各自取验证最好的格子，未进入确认的格子不读取留出。"""
    out = {}
    for t, size, alg in product(TASKS, SIZES, NEURAL):
        pairs = []
        for b in SIZES[size]:
            row = records[f"{t}-{b}"][alg]
            scores = row["screen"]
            pair = [max(item["valid"] for item in half)/row["v_size"]
                    for half in (scores[:4], scores[4:])]
            pairs.append(pair)
        a, d = np.mean(pairs, axis=0)
        out[f"{t}/{size}/{alg}"] = dict(raw=float(a), degree=float(d),
                                       degree_minus_raw=float(d-a), by_bag=pairs)
    return out
