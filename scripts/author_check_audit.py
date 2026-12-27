"""独立核算的额外边界检查。纯合成轨迹和计数，不访问真实实验目录。"""
from copy import deepcopy
from hashlib import sha256
import os
from pathlib import Path

import numpy as np

from authorgin import gate, recipes, statistics_b
from author_verify_b import (BASE, CONFIRM, METHODS, check_score, diagnose,
                             replay, selections)
from countgin.base import need, record


def caught(fn):
    try:
        fn()
    except ValueError:
        return
    raise ValueError("应拒绝的例子被接受")


def trajectory(cell, rising, method="gin", seed=5310, jumps=()):
    cfg = recipes.recipe(method, cell)
    log = []
    best, level, lr = 0, 30, cfg.rate
    for epoch in range(1, cfg.limit+1):
        lr = cfg.lr(epoch, best, lr)
        if epoch == 1 or rising or epoch in jumps:
            best = epoch
            level += 1
        log.append([level, 1., lr])
        if cfg.stop(epoch, best):
            break
    n = len(log)
    return dict(epochs=n, history=log, best=best, hits=level, loss=1., cell=cell, seed=seed,
                method=method, train_hits=500, weights="x"*64, steps=cfg.updates*n,
                capped=n == cfg.limit and (best >= 333 if cfg.step else not cfg.stop(n, best)))


def training():
    ledger = recipes.ledger()
    jobs = [trajectory(0, False), trajectory(0, True, "gt"), trajectory(4, True),
            trajectory(4, False), trajectory(5, False, jumps=(30, 60, 90, 120)),
            trajectory(2, False, jumps=(65, 120, 180, 240, 283, 318)),
            trajectory(3, False, jumps=(65, 120, 180, 240, 283, 333))]
    lengths = [j["epochs"] for j in jobs]
    need(lengths == [120, 350, 300, 36, 155, 350, 350] and
         [j["capped"] for j in jobs] == [False, True, True, False, False, False, True],
         "人造日程")
    for item in jobs:
        def verify(x):
            replay(x["method"], x, 500, ledger, False)
        verify(item)
        bad = deepcopy(item)
        bad["history"][-1][2] *= 2
        caught(lambda: verify(bad))
        caught(lambda: verify(dict(item, capped=not item["capped"])))
        early = dict(item, history=item["history"][:-1], epochs=item["epochs"]-1,
                     steps=item["steps"]-(item["steps"]//item["epochs"]))
        caught(lambda: verify(early))

    screening = [trajectory(i, i == 4) for i in range(8)]
    picks = [trajectory(i, False, seed=s) for i in (0, 4) for s in CONFIRM]
    fold = dict(nt=800, nv=500, selected=dict(gin=picks[3:], original=picks[:3]))
    need(selections("gin", screening+picks, fold, ledger, False), "应另训原版")
    swapped = deepcopy(fold)
    swapped["selected"]["gin"] = swapped["selected"]["original"]
    caught(lambda: selections("gin", screening+picks, swapped, ledger, False))

    for count in (4, 5):
        for end in (0, 7):
            chosen = [end*8+end]*count+[27]*(10-count)
            ends = [count, 0] if not end else [0, count]
            diag = dict(choices=chosen, trials=10, weak=0, cap=0, edge_c=count, edge_gamma=count,
                        c_low_high=ends, gamma_low_high=ends,
                        limited=[] if count == 4 else ["C", "gamma"])
            folds = [dict(nt=800, majority=400, selected=dict(svm=[
                dict(cell=i, train_hits=600, capped=False)])) for i in chosen]
            diagnose(folds, "svm", diag)
            caught(lambda: diagnose(folds, "svm", dict(diag, limited=["C"])))
    return lengths


def fixture(case):
    fit = dict(diagnostics={}, datasets={})
    part = dict(datasets={})
    result = dict(counts={}, diagnostics=fit["diagnostics"], evaluated={}, receipts={})
    for k, nc in (("rb", 2), ("r5", 5)):
        fit["diagnostics"][k] = {m: dict(limited=["cap"] if case == "limited"
                                          and m == "tree" else []) for m in METHODS}
        result["counts"][k] = []
        meta = [dict(n=100, nt=800, selected=dict(gin=[1], original=[0])) for _ in range(10)]
        fit["datasets"][k] = meta
        part["datasets"][k] = dict(split=dict(fold_n=[100]*10, fold_groups=[50]*10))
        for i in range(10):
            y, group = np.arange(100) % nc, np.arange(100)//2
            outputs = {}
            for m in METHODS:
                rows = np.tile(y, (1 if m in BASE else 3, 1)).astype(np.int16)
                misses = 10
                if m == "gin":
                    misses = dict(stable=1, tie=10, behind=16, limited=1,
                                  unresolved=20 if i < 4 else 0)[case]
                rows[:, :misses] = (rows[:, :misses]+1) % nc
                outputs[m] = rows
            records = statistics_b.grouped(y, group, outputs, nc)
            result["counts"][k].append(records)
            result["receipts"][f"{k}-{i}"] = "toy"
        result["evaluated"][k] = statistics_b.evaluate(result["counts"][k], meta,
                                                        fit["diagnostics"][k])
    return fit, part, result


def scoring():
    examples = []
    for case in ("stable", "behind", "tie", "unresolved", "limited"):
        fit, part, doc = fixture(case)
        proof = check_score(fit, part, doc)
        for item in proof["comparisons"].values():
            need(item["status"] == ("unresolved" if case == "limited" else case), "判定分支")
        wrong = deepcopy(doc)
        wrong["evaluated"]["r5"]["paired"]["gt"]["accuracy"]["low"] -= .001
        caught(lambda: check_score(fit, part, wrong))
        other = deepcopy(doc)
        other["evaluated"]["rb"]["status"] = "behind" if case == "stable" else "stable"
        caught(lambda: check_score(fit, part, other))
        examples.append(case)
    return examples


if __name__ == "__main__":
    need(os.environ["CUDA_VISIBLE_DEVICES"] == "" and gate.root().parent.name == "rank",
         "只用 B 服务器 CPU")
    sha = gate.bound()
    code = Path(__file__).with_name("author_verify_b.py")
    print(record(gate.root()/"reports"/("audit-test-"+sha[:10]+".json"), dict(
        commit=sha, synthetic=True, environment=gate.environment(), checked=training(),
        cases=scoring(), checker=sha256(code.read_bytes()).hexdigest())))
