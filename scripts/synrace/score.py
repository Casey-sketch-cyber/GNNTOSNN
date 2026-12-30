"""封存全部预测后的一次性核对及计分。没有模型、拟合、推断或选参调用。"""
from __future__ import annotations

import json
import sys

import numpy as np

from .blind import audit_blind
from .common import (ALL, GROUPS, SPLITS, TASKS, TRAD, UNITS, check, count, date, digest,
                     fetch, label, record)
from .corpus import inventory, transient, truth
from .metrics import SIZES, evaluate
from .recording import check_record, finish, location, stamp
from .report_io import reports_for


def read_all(work, pred):
    store = {t: {p: {} for p in SPLITS} for t in TASKS}
    total = 0
    for t, b in GROUPS:
        tag = label(t, b)
        for p in SPLITS:
            store[t][p][b] = {}
        for a in UNITS:
            path = work/"pred"/tag/a/"prediction.json"
            with transient(path) as raw:
                check(digest(raw) == pred["workers"][tag][a]["sha"], "prediction hash")
                result = json.loads(raw)
            check(set(result) == set(SPLITS), "prediction split")
            for p, bundle in result.items():
                check(set(bundle) == (set(TRAD) if a == "classic" else {a}), "prediction method")
                for method, models in bundle.items():
                    check(len(models) == (1 if method in TRAD else count(b)), "models")
                    for row in models:
                        check(len(row) == 512 and all(type(v) is int and v in (0, 1) for v in row),
                              "prediction values")
                        total += 512
                    store[t][p][b][method] = models
        check(all(set(store[t][p][b]) == set(ALL) for p in SPLITS), "method coverage")
    check(total == 612*2*512, "prediction volume")
    return store


def mark(outputs, order, k):
    check(len(order) == 256 and [z[0] for z in order] ==
          [str(j) for j in range(k) for _ in range(256//k)], "stratum order")
    ix = np.asarray([pair[1:] for pair in order])
    check(np.array_equal(np.sort(ix.ravel()), np.arange(512)), "matches")
    blocks = {size: {a: [] for a in ALL} for size in SIZES}
    for b in range(9):
        for a in ALL:
            stack = np.asarray(outputs[b][a], dtype=np.uint8)
            hits = stack[:, ix]
            hits[:, :, 1] = 1-hits[:, :, 1]
            blocks["small" if b < 8 else "full"][a].append(hits.tolist())
    return blocks


def main():
    s, d, rev = location()
    reports_for(s, ("scores.json", "prediction-audit.json"))
    expected, = sys.argv[1:]
    pred = check_record(s, "predicted", expected)
    diag = check_record(s, "diagnosed", pred["diagnosed_sha"])
    fit = check_record(s, "fitted", diag["fitted_sha"])
    report = fetch(s/"reports"/"training.json", diag["report"])
    check(pred["answers_opened"] is False and pred["fitted_sha"] == diag["fitted_sha"]
          and report["fitted"] == fit, "phase chain")
    work = s/"run1"
    orig = inventory(d)
    check(audit_blind(work, fit, pred, orig) == pred["models"], "frozen predictions")
    out = work/"correct"
    out.mkdir(mode=0o700)
    doc = stamp("scored", rev)
    doc.update(predicted_sha=expected, correct_sha={}, training_sha=diag["report"])
    collected = read_all(work, pred)
    doc["predictions_checked_at"] = date()
    def consume(t, p):
        name = f"{t}-{p}.json"
        check(name not in doc["correct_sha"], "second scoring attempt")
        pairs = truth(d, work, orig, t, p)
        hits = mark(collected[t][p], pairs, 8 if t in ("M", "R") else 2)
        doc["correct_sha"][name] = record(out/name, hits, 0)
        return hits
    results = evaluate(consume, report["diagnostics"])
    check(len(doc["correct_sha"]) == 8, "missing hit file")
    audit_blind(work, fit, pred, inventory(d))
    results.update(predicted_sha=expected, training_sha=diag["report"], code=rev,
                   protocol=doc["spec"], units="fraction", predictions=612*2*512)
    doc["scores_sha"] = record(s/"reports"/"scores.json", results)
    doc["prediction_receipt"] = record(s/"reports"/"prediction-audit.json", pred)
    finish(s, doc)


if __name__ == "__main__":
    main()
