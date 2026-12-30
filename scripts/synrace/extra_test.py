"""独立人造目录的衔接与统计边界补测。"""
from fractions import Fraction

import numpy as np

from .blind import audit_blind
from .common import (GROUPS, SPLITS, TASKS, UNITS, check, count, label,
                     record)
from .diagnose import verify_resources
from .dispatch import queues, target
from .metrics import contrast
from .recheck import compare, require_same
from .report_io import reports_for


def more_stats():
    err = {"numeric": 0, "max_abs": 0., "exact": 0}
    for n in (5, 8):
        for k in (2, 8):
            a = [[Fraction(int(i % 4 == 0)) for i in range(256)] for _ in range(n)]
            b = [[Fraction(1, 2)]*256 for _ in range(n)]
            ref = compare(a, b, k)
            got = contrast(np.asarray(a, dtype=float), np.asarray(b, dtype=float), k)
            require_same(got, ref, "single column component", err)
            check(got["U"] == 0 and got["V"] > 0 and abs(got["df"]-(256-k)) < 1e-10 and
                  got["gap"] == -.25 and got["one_sided_p"] > .5, "column-only negative")
    x = np.full((5, 256), .07)
    flat = contrast(x, x*0., 8)
    check(flat["U"] == flat["V"] == 0 and flat["df"] == 4, "constant variance")
    return err


def extra_files(out, pred):
    # 所有文件都来自测试替身，和正式目录、原图没有任何交集。
    folder = reports_for(out, ("mock.json",))
    record(folder/"mock.json", {})
    try:
        reports_for(out, ("mock.json",))
    except ValueError as e:
        check("already exists" in str(e), "report gate")
    else:
        raise AssertionError("reused output")
    share = out/"share"
    share.mkdir(mode=0o700)
    pre = {"code": "f0"}
    fit = dict(code="f0", prepared_sha="p", workers={})
    receipt = dict(source={}, controller="s0", training="f0", prepared="p", grants={},
                   start=1, finished=2, mock="sim", pilot={}, cpu={}, jobs=[])
    record(share/"start.json", dict(start=1, controller="s0"))
    for p, field in (("window.json", "baseline"), ("stop-at-handoff.json", "stop"),
                     ("monitor.jsonl", "sampling_sha")):
        receipt[field] = record(share/p, [])
    expected = queues()[1]
    source = {"files": {}}
    pred.update(code="b0", graphs={})
    for t in TASKS:
        pred["graphs"][t] = {}
        folder = out/"blind"/t
        folder.mkdir(parents=True, mode=0o700)
        for part in SPLITS:
            sha = record(folder/(part+".jsonl"), [], 0)
            source["files"][f"{t}_{part}.graphs.jsonl"] = sha
            pred["graphs"][t][part] = sha
    for t, b in GROUPS:
        tag = label(t, b)
        entry = fit["workers"][tag] = {}
        for a in UNITS:
            device = "" if a == "classic" else str(b % 2)
            fp = out/"fit"/tag/a
            fp.mkdir(parents=True, mode=0o700)
            h = record(fp/"done.json", dict(test=True, k=tag, alg=a))
            entry[a] = dict(device=device, sha=h)
            if a == "classic":
                receipt["cpu"][tag] = h
            else:
                j = expected.index((t, b, a))
                record(fp/"resources.json", dict(pilot=j == 0, shared=True, other_processes=1))
                receipt["jobs"].append(dict(index=j, job=[t, b, a], done=h, card=device, trial=j == 0,
                                            shared=True, max_mib=1024, min_free=69000))
            pr = out/"pred"/tag/a
            target_spec = target("blind", t, b, a, "b0", device, {"graphs": pred["graphs"][t],
                                                                  "fit": h})
            job = pred["workers"][tag][a]
            job.update(device=device, assignment=record(pr/"assignment.json", target_spec),
                       target=target_spec["target"], seconds=1., models=3 if a == "classic" else count(b))
            record(pr/"exit.json", dict(status=0))
            record(pr/"done.json", job)
    record(share/"finished.json", receipt)
    r = verify_resources(out, fit, pre)
    check(r["shared_jobs"] == 216 and r["preserved_classic"] == 36, "control history")
    check(audit_blind(out, fit, pred, source) == 612, "predictions")
    pred["workers"]["M-0"]["gin0"]["models"] += 1
    try:
        audit_blind(out, fit, pred, source)
    except ValueError as e:
        check("assignment" in str(e), "receipt error")
    else:
        raise AssertionError("altered receipt accepted")
    return {"training_jobs": 252, "prediction_jobs": 252, "predictors": 612,
            "blocked_duplicate": True, "bad_receipt_refused": True}
