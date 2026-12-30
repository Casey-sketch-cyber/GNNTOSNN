"""只在假目录验证一个原分段、两个备用分段与三份匿名报告。"""
from __future__ import annotations

import contextlib
from copy import deepcopy
import io
import sys
from unittest.mock import patch

from . import diagnose_spare as report
from . import ledger, spare, spare_ledger
from .common import (TRAD, allow_only, check, date, digest, encode, fetch, label,
                     record, write)
from .diagnose import diagnose
from .dispatch import queues, target
from .lane import Lane
from .ledger import FIT, INITIAL, PREP, SECOND, inventory_rows, manifest_head
from .recording import location, sources
from .resource_test import fail
from .score_test import pretend_metadata
from .segment_queue import loop
from .segment_test import ORIG, SLOTS
from .spare_test import NEW, card


def simulate(root, rev, previous):
    pre = dict(sets={}, probes={})
    fit = dict(prepared_sha=PREP, workers={}, code=FIT, counts={"classic": 6336, "neural": 2232})
    work = root/"run1"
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

    (root/"logs").mkdir(mode=0o700)
    scripts = sources()

    def receipt(key, obj):
        folder = root/"probes"/key
        folder.mkdir(parents=True, mode=0o700)
        return record(folder/"receipt.json", dict(sources=scripts, formal_data=False, **obj))

    earlier = receipt("sharetest2", dict(code=SECOND, ok=True))
    resource = receipt("resourcetest1", dict(code=report.legacy.RESOURCE_REV, ok=True))
    checks = {}
    for key, (version, _) in report.PROOFS.items():
        if key == "deliverycheck1":
            stub = dict(success=True, jobs=252, reports=3, rejected=6)
        elif key == spare_ledger.TEST_DIR:
            stub = dict(ok=True, tests=dict(mixed=True, rows=252, suffix=213, tamper_rejected=3))
        else:
            stub = dict(ok=True)
        checks[key] = (version, receipt(key, dict(code=version, **stub)))
    sim = receipt(report.TEST, dict(code=rev, jobs=252, reports=3, rejected=8, segments=3,
                                    success=True))
    head = manifest_head(inventory_rows(work, pre), [previous], INITIAL)
    for i in (1, 2, 3):
        tag = f"seg{i:03d}"
        stage = work/"segments"/tag
        stage.mkdir(parents=True, mode=0o700)
        old = i == 1
        key = "segmenttest1" if old else spare_ledger.TEST_DIR
        code, token = checks[key]
        start = dict(code=code, source=scripts, previous=record(stage/"prefix.json", head),
                     states=head["states"], origin=ORIG, test=token, test_dir=key,
                     window=record(stage/"warm.json", []))
        if not old:
            start["spare"] = code
        start["from"] = head["next_index"]
        lanes = ({d: Lane(d, ORIG[d], INITIAL[d]) for d in SLOTS} if old
                 else spare.build(ORIG, head["states"]))
        now = [0]
        pending, hashes, events = {}, {}, []

        def sample():
            who = ORIG if old else NEW
            cards = {d: card(load=50) for d in SLOTS}
            if now[0] < 660:
                cards["0"] = card(who["0"])
                if i == 3:
                    cards["1"] = card(who["1"])
            elif i == 3:
                cards = {d: card() for d in SLOTS}
            for pid, d in pending.items():
                cards[d]["apps"][pid] = cards[d]["early"][pid] = 1000
            return dict(ts=clock(), cards=cards), {d: {who[d][0]: 5} for d in SLOTS}

        def clock():
            return i*10000+now[0]

        def step(_):
            # 无在途且没有可用卡时才加速假时钟，触发两小时等待的真实分支。
            now[0] += 7201 if i < 3 and now[0] > 680 and not pending else 4

        class Process:
            def __init__(self, job, dev, proof):
                self.pid = 1200+len(hashes)
                self.until = clock()+8
                pending[str(self.pid)] = dev
                hashes[job] = create(job, dev, proof)

            def poll(self):
                if clock() < self.until:
                    return None
                del pending[str(self.pid)]
                return 0

        why, jobs = loop(gpu, head["next_index"], lanes, sample, Process,
                         lambda j, d, rc: hashes[j], events.append, lambda: False,
                         clock=clock, wait=step)
        check(why == ("complete" if i == 3 else "idle") and jobs, "test stop")
        log = write(stage/"monitor.jsonl", b"".join(encode(e) for e in events))
        end = dict(reason=why, start=record(stage/"start.json", start), observations=log,
                   next_index=head["next_index"]+len(jobs), jobs=jobs,
                   states={d: l.persist() for d, l in lanes.items()})
        end["from"] = head["next_index"]
        record(stage/"end.json", end)
        write(root/"logs"/(tag+".log"), b"test\n")
        write(root/"logs"/(tag+".exit"), b"0\n")
        head = spare_ledger.snapshot(root, pre, archived=True)
    return head, pre, fit, meta, checks, sim, earlier, resource


def evaluate(root, rev):
    def mock(p, spec):
        check(fetch(p/"assignment.json") == spec, "mock assignment")
        return fetch(p/"done.json")

    work = root/"run1"
    prev = dict(code=SECOND, start=1, end=3, stop="no card for 30 minutes", evidence={}, logs={})
    with patch.object(ledger, "validate", mock), patch.object(spare_ledger, "first", return_value={}), \
            patch.object(spare_ledger, "check_code"), patch.object(spare_ledger, "anchors", return_value=ORIG), \
            patch.object(spare_ledger, "prior_segment", return_value=prev):
        head, pre, fit, meta, checks, sim, earlier, resource = simulate(root, rev, prev)
        sealed = record(work/"segments"/"sealed.json", head)
        with patch.object(report.legacy, "TEST2", earlier), \
                patch.object(report.legacy, "RESOURCE_TEST", resource), \
                patch.object(report.legacy, "supplemental", return_value={}), \
                patch.object(report, "location", return_value=(root, None, rev)), \
                patch.object(report, "check_fit", return_value=(pre, fit)), \
                patch.object(report, "PROOFS", checks), \
                patch.object(report, "HANDOVER", head["segments"][2]["previous"]):
            audit = report.legacy.details(work, head, fit)
            rows = report.breakdown(work, head, audit)["numbered"]
            check([r["trials"] for r in rows] == [1, 1, 1] and rows[2]["idle"] > 0
                  and all(r["shared"] for r in rows)
                  and rows[1]["used"] == {"0": True, "1": False}
                  and rows[2]["used"] == {"0": True, "1": True}, "mixed accounting")
            altered = deepcopy(head)
            altered["segments"][2]["previous"] = "invalid"
            fail(lambda: report.checks(root, altered), "wrong handover")
            altered = deepcopy(head)
            altered["segments"][3]["code"] = spare_ledger.ORIGINAL
            fail(lambda: report.checks(root, altered), "segment and simulation mismatch")
            altered = deepcopy(head)
            altered["states"]["0"]["used"] = False
            fail(lambda: report.breakdown(work, altered, audit), "segment totals")
            prior = checks[spare_ledger.TEST_DIR]
            with patch.dict(checks, {spare_ledger.TEST_DIR: (prior[0], "invalid")}):
                fail(lambda: report.checks(root, head), "segment and simulation mismatch")
            fail(lambda: report.source_match({"scripts/a": "v2"}, {"scripts/a": "v1"}),
                 "script changed")
            fail(lambda: report.legacy.assemble(work, pre, fit, "x", sealed, head, {},
                 {"pid": "bad"}, report.stamp("diagnosed", rev)), "privacy")
            with patch.object(sys, "argv", ["mock", "fitted", "bad", sim]):
                fail(report.main, "file hash")
            with patch.object(sys, "argv", ["mock", "fitted", sealed, sim]), \
                    contextlib.redirect_stdout(io.StringIO()):
                report.main()
                fail(report.main, "phase")
    doc = fetch(work/"diagnosed.json")
    training = fetch(root/"reports"/"training.json", doc["report"])
    evidence = fetch(root/"reports"/"preflight.json", doc["files"]["preflight.json"])
    data = fetch(root/"reports"/"fit-records.json", doc["files"]["fit-records.json"])
    flags, odd = diagnose(meta)
    supplemental = evidence["supplemental_synthetic"]
    check(doc["complete"] and doc["manifest"] == sealed and data == meta and
          training["diagnostics"] == flags and training["ineligible_nonchance"] == odd
          and len(odd) == doc["warnings"] == 1 and len(supplemental) == 6 and
          supplemental[report.TEST]["sha"] == sim and
          training["resources"]["breakdown"]["numbered"] == rows, "report binding")
    return dict(jobs=len(head["rows"]), reports=1+len(doc["files"]), segments=len(rows),
                rejected=8, signed=digest(encode(doc)))


def main():
    s, d, rev = location()
    check(len(sys.argv) == 1, "fixed simulation")
    allow_only(d, s/"run1", [])
    out = s/"probes"/report.TEST
    out.mkdir(mode=0o700)
    info = dict(start=date(), code=rev, sources=sources(), formal_data=False)
    info.update(evaluate(out/"synthetic", rev), end=date(), success=True)
    print("receipt", record(out/"receipt.json", info), flush=True)


if __name__ == "__main__":
    main()
