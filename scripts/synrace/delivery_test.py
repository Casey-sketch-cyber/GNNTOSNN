"""在假目录中演练完整的分段清单回放、诊断报告生成和拒绝路径。"""
from __future__ import annotations

import contextlib
from copy import deepcopy
import io
import sys
from unittest.mock import patch

from . import diagnose_segments as report
from . import ledger
from .common import (TRAD, allow_only, check, date, digest, encode, fetch, label,
                     record, write)
from .dispatch import queues, target
from .lane import Lane
from .ledger import FIT, INITIAL, PREP, SECOND, inventory_rows, manifest_head
from .recording import location, sources
from .resource_test import fail
from .score_test import pretend_metadata
from .segment_queue import loop
from .segment_test import ORIG, SLOTS, sample


def fixture(root, rev):
    work = root/"run1"
    pre = dict(sets={}, probes={})
    fit = dict(prepared_sha=PREP, workers={}, code=FIT, counts={"classic": 6336, "neural": 2232})
    meta = pretend_metadata()
    cpu, gpu = queues()

    def create(job, device, res):
        t, b, alg = job
        tag = label(t, b)
        folder = work/"fit"/tag/alg
        folder.mkdir(mode=0o700, parents=True)
        space = pre["sets"].setdefault(tag, {})
        spec = target("fit", t, b, alg, FIT, device, space)
        assignment = record(folder/"assignment.json", spec)
        if device:
            record(folder/"resources.json", dict(res, training_version=FIT))
            data = meta[tag][alg]
        else:
            data = {a: meta[tag][a] for a in TRAD}
        h = record(folder/"fit.json", data)
        saved = dict(sha=h, device=device, assignment=assignment, target=spec["target"],
                     seconds=1, gpu_name="NVIDIA RTX 6000D" if device else None,
                     tried=(13 if b == 8 else 10) if device else 176)
        fit["workers"].setdefault(tag, {})[alg] = saved
        record(folder/"exit.json", dict(status=0, end="1970-01-01T00:00:00+00:00"))
        return record(folder/"done.json", saved)

    for job in cpu:
        create(job, "", None)
    for j, job in enumerate(gpu[:3]):
        dev = "1" if j else "0"
        create(job, dev, dict(index=dev, shared=True, pilot=j < 2, other_processes=1))
    previous = dict(code=SECOND, start=1, end=3, stop="no card for 30 minutes", evidence={}, logs={})
    initial = manifest_head(inventory_rows(work, pre), [previous], INITIAL)
    stage = work/"segments"/"seg001"
    stage.mkdir(parents=True, mode=0o700)
    trials = root/"probes"
    for name in ("sharetest2", "resourcetest1", "segmenttest1", "deliverycheck1"):
        (trials/name).mkdir(parents=True, mode=0o700)
    mocks = {}
    for key, code in (("sharetest2", SECOND), ("resourcetest1", report.RESOURCE_REV),
                      ("segmenttest1", rev)):
        mocks[key] = record(trials/key/"receipt.json", dict(code=code, sources=sources(),
                            ok=True, formal_data=False))
    simulation = record(trials/"deliverycheck1"/"receipt.json", dict(success=True, code=rev,
                        formal_data=False, jobs=252, rejected=6, reports=3, sources=sources()))
    slots = {d: Lane(d, ORIG[d], INITIAL[d]) for d in SLOTS}
    t = [1000]
    children = {}
    log = []
    hashes = {}

    def poll():
        cards = {d: sample(d) for d in SLOTS}
        for pid, p in children.items():
            cards[p.dev]["early"][pid] = cards[p.dev]["apps"][pid] = 1100
        return dict(ts=t[0], cards=cards), {"0": {"70": 5}, "1": {"71": 5}}

    class Proc:
        def __init__(self, job, dev, proof):
            self.dev = dev
            self.pid = 1200+len(hashes)
            self.until = t[0]+8
            children[str(self.pid)] = self
            hashes[job] = create(job, dev, proof)

        def poll(self):
            if t[0] < self.until:
                return None
            del children[str(self.pid)]
            return 0

    def step(seconds):
        t[0] += 4

    warm = []
    for _ in range(151):
        r, _ = poll()
        for d, lane in slots.items():
            lane.sample(t[0], r["cards"][d], {}, {}, warm_only=True)
        warm.append(r)
        step(4)
    start = dict(code=rev, source=sources(), previous=record(stage/"prefix.json", initial),
                 states=INITIAL, window=record(stage/"warm.json", warm), origin=ORIG,
                 test=mocks["segmenttest1"], test_dir="segmenttest1")
    start["from"] = 3
    why, results = loop(gpu, 3, slots, poll, Proc, lambda job, dev, rc: hashes[job], log.append,
                        lambda: False, clock=lambda: t[0], wait=step)
    check(why == "complete" and len(results) == 213, "suffix")
    result = dict(start=record(stage/"start.json", start), reason=why, next_index=216,
                  jobs=results, states={d: l.persist() for d, l in slots.items()},
                  observations=write(stage/"monitor.jsonl", b"".join(encode(row) for row in log)))
    result["from"] = 3
    record(stage/"end.json", result)
    (root/"logs").mkdir(mode=0o700)
    write(root/"logs"/"seg001.exit", b"0\n")
    write(root/"logs"/"seg001.log", b"simulated\n")
    return pre, fit, previous, mocks, simulation, meta


def evaluate(root, rev):
    def validate(p, spec):
        check(fetch(p/"assignment.json") == spec, "mock assignment")
        return fetch(p/"done.json")

    work = root/"run1"
    with patch.object(ledger, "validate", validate), patch.object(ledger, "first", return_value={}), \
            patch.object(ledger, "check_code"), patch.object(ledger, "anchors", return_value=ORIG):
        pre, fit, previous, mocks, simulation, meta = fixture(root, rev)
        with patch.object(ledger, "prior_segment", return_value=previous), \
                patch.object(report, "TEST2", mocks["sharetest2"]), \
                patch.object(report, "RESOURCE_TEST", mocks["resourcetest1"]), \
                patch.object(report, "location", return_value=(root, None, rev)), \
                patch.object(report, "check_fit", return_value=(pre, fit)), \
                patch.object(report, "supplemental", return_value={}):
            head = ledger.snapshot(root, pre, archived=True)
            sealed = record(work/"segments"/"sealed.json", head)
            orig = report.details(work, head, fit)
            check(orig["jobs"] == orig["shared_jobs"] == 216 and len(orig["trials"]) == 4 and
                  [r["resource_pass"] for r in orig["trials"]] == [False, True, True, True],
                  "trial accounting")
            bad = deepcopy(head)
            bad["rows"][-1]["hashes"]["done.json"] = "x"
            fail(lambda: report.details(work, bad, fit), "receipt binding")
            bad = deepcopy(head)
            bad["rows"][-1]["hashes"]["resources.json"] = "x"
            fail(lambda: report.details(work, bad, fit), "file hash")
            fail(lambda: report.details(work, dict(head, next_index=215), fit), "sealed head")
            fail(lambda: report.assemble(work, pre, fit, "x", sealed, head, {}, {"pid": "bad"},
                 report.stamp("diagnosed", rev)), "privacy")
            with patch.object(sys, "argv", ["mock", "fitted", "x", simulation]):
                fail(report.main, "file hash")
            with patch.object(sys, "argv", ["mock", "fitted", sealed, simulation]), \
                    contextlib.redirect_stdout(io.StringIO()):
                report.main()
                fail(report.main, "phase")
    note = fetch(work/"diagnosed.json")
    aud = fetch(root/"reports"/"training.json", note["report"])
    flags, warnings = report.diagnose(meta)
    check(aud["files"] == note["files"] and aud["diagnostics"] == flags and note["complete"]
          and note["manifest"] == aud["resources"]["manifest"] == sealed
          and aud["ineligible_nonchance"] == warnings and note["warnings"] == len(warnings) == 1,
          "diagnostics")
    evidence = fetch(root/"reports"/"preflight.json", note["files"]["preflight.json"])
    data = fetch(root/"reports"/"fit-records.json", note["files"]["fit-records.json"])
    check(data == meta and len(evidence["supplemental_synthetic"]) == 4 and
          evidence["supplemental_synthetic"]["deliverycheck1"]["sha"] == simulation,
          "evidence binding")
    return dict(jobs=len(head["rows"]), reports=1+len(note["files"]), rejected=6,
                trials=len(orig["trials"]), signed=digest(encode(note)))


def main():
    s, d, rev = location()
    check(len(sys.argv) == 1, "fixed simulation")
    allow_only(d, s/"run1", [])
    out = s/"probes"/"deliverycheck1"
    out.mkdir(mode=0o700)
    info = dict(start=date(), code=rev, sources=sources(), formal_data=False)
    info.update(evaluate(out/"synthetic", rev), end=date(), success=True)
    print("receipt", record(out/"receipt.json", info), flush=True)


if __name__ == "__main__":
    main()
