"""只构造匿名占位凭据，覆盖两段接续后的审核边界。"""
from __future__ import annotations

from copy import deepcopy
import contextlib
import io
import sys
from unittest.mock import patch

from . import resource_audit as audit
from .common import allow_only, check, date, digest, encode, fetch, label, record, write
from .continue_fit import EVIDENCE, FIT, OLD, ORIGINAL_LOGS, PREFIX, PREP, STOP
from .dispatch import queues
from .recording import location, sources
from .resource_pair import admission
from .share_test import samples


def fail(f, fragment):
    try:
        f()
    except ValueError as e:
        check(fragment in str(e), "unexpected gate: "+str(e))
    else:
        raise AssertionError("alteration accepted")


def exercise(root):
    work = root/"simulation"
    out = work/"share2"
    out.mkdir(parents=True, mode=0o700)
    dummy = root/"probes"/"sharetest2"
    dummy.mkdir(parents=True, mode=0o700)
    token = record(dummy/"receipt.json", dict(code="mock", ok=True, formal_data=False, sources={}))
    _, jobs = queues()
    old = dict(start="first", mock="first-test", grants={
        "0": {"pid": "70"}, "1": {"pid": "71"}})
    observations = samples(151)
    sm = [dict(ts=r["ts"], cards={d: dict(pids=[g["pid"]], values=[4], missing=[])
               for d, g in old["grants"].items()}) for r in observations[-40:]]
    window = dict(gpu=observations, sm=sm)
    grants = admission(window, old["grants"], 600)
    start = dict(controller="mock", source={}, training=FIT, mock=token, prepared=PREP,
                 baseline=record(out/"window.json", window), start="second", grants=grants,
                 prefix=PREFIX, previous=OLD, old_evidence=EVIDENCE, old_logs=ORIGINAL_LOGS,
                 first_training=True, first_resource_pass=False, stop=STOP, cpu={})
    workers = {}
    for t, b, alg in queues()[0]:
        key = label(t, b)
        p = work/"fit"/key/alg
        p.mkdir(parents=True, mode=0o700)
        start["cpu"][key] = record(p/"done.json", dict(test=key))
        workers[key] = {}
    record(out/"start.json", start)
    rows, events = [], []
    for idx, (task, bag, alg) in enumerate(jobs):
        tag = label(task, bag)
        folder = work/"fit"/tag/alg
        folder.mkdir(mode=0o700)
        shared = idx < 110
        d = str(idx % 2)
        item = workers[tag][alg] = dict(device=d, test=True)
        done = record(folder/"done.json", item)
        record(folder/"resources.json", dict(index=d, shared=shared, other_processes=int(shared),
               pilot=idx < 2, training_version=FIT, scheduler="shared-resume" if idx else "shared",
               clean=3, free_mib=72001, use=12, sm="-"))
        if idx:
            job = [task, bag, alg]
            row = dict(job=job, index=idx, card=d, trial=idx == 1, shared=shared,
                       observed=3, max_mib=1050, min_free=69910, measures=5,
                       numeric=3 if shared else 0, dash=2 if shared else 0, done=done)
            rows.append(row)
            events.extend([dict(start=idx, job=job, gpu=d, shared=shared),
                           dict(ts=idx, capacity={}), dict(end=idx, completed=idx)])
    fh = write(out/"monitor.jsonl", b"".join(encode(e) for e in events))
    pilot = {k: v for k, v in rows[0].items() if k != "done"}
    doc = dict(start, jobs=rows, pilot=pilot, sampling_sha=fh, finished="third")
    record(out/"finished.json", doc)
    fit = dict(code=FIT, prepared_sha=PREP, workers=workers)
    def assess():
        return audit.assess(work, {"code": FIT}, fit, "mock", token)
    # 旧原件、真实源码目录和首37项由正式入口对照已锁定摘要，模拟不读取它们。
    with patch.object(audit, "previous", return_value=old), \
            patch.object(audit, "check_code"), patch.object(audit, "files", return_value=PREFIX):
        verified = assess()
        check(verified["jobs"] == 216 and verified["shared_jobs"] == 110 and
              verified["first"]["resource_pass"] is False and verified["first"]["training_pass"]
              and b'"pid"' not in encode(verified), "report scope")
        workers["M-8"]["gcn"]["device"] = "1"
        fail(assess, "original unit")
        workers["M-8"]["gcn"]["device"] = "0"
        workers["R-8"]["sage"]["device"] = "0"
        fail(assess, "suffix identity")
        workers["R-8"]["sage"]["device"] = "1"
        with patch.object(audit, "files", return_value="other"):
            fail(assess, "original jobs")
        altered = deepcopy(events)
        altered[2], altered[3] = altered[3], altered[2]
        fail(lambda: audit.timeline(altered, rows, 1), "before successful trial")
        fail(lambda: audit.timeline(events[:-1], rows, 1), "queue boundaries")
        fail(lambda: audit.timeline(events+[events[-1]], rows, 1), "out of sequence")
        fail(lambda: audit.timeline(events+[dict(draining=["mock"])], rows, 1), "recorded run")
        (out/"window.json").rename(out/"old-window.json")
        record(out/"window.json", {})
        fail(assess, "queues")
        (out/"window.json").rename(out/"bad-window.json")
        (out/"old-window.json").rename(out/"window.json")
        (out/"monitor.jsonl").rename(out/"prior.jsonl")
        record(out/"monitor.jsonl", {})
        fail(assess, "queues")
    return dict(jobs=216, first=1, suffix=215, shared=110, rejected=9, report=digest(encode(verified)))


def entry(out, rev):
    """用合成前置凭据走通完整报告写入和重读，诊断内容、真实目录及历史回执用替身。"""
    from . import diagnose_live as live
    fake = out/"entry"
    phase = fake/"run1"
    phase.mkdir(parents=True, mode=0o700)
    for tag in ("sharetest2", "resourcetest1"):
        (fake/"probes"/tag).mkdir(mode=0o700, parents=True)
    earlier = record(fake/"probes"/"sharetest2"/"receipt.json", {"marker": "synthetic"})
    simulated = record(fake/"probes"/"resourcetest1"/"receipt.json", dict(
        code=rev, sources=sources(), success=True, formal_data=False, jobs=216, suffix=215,
        rejected=9, entry=True))
    pre = {"probes": {}}
    fit = {"prepared_sha": "test", "counts": {}}
    with patch.object(live, "TEST", earlier), \
            patch.object(live, "location", return_value=(fake, None, rev)), \
            patch.object(live, "check_fit", return_value=(pre, fit)), \
            patch.object(live, "extract", return_value={"case": 1}), \
            patch.object(live, "diagnose", return_value=({}, [])), \
            patch.object(live, "assess", return_value={"mock": True}), \
            patch.object(live, "supplemental", return_value={}), \
            patch.object(sys, "argv", ["mock", "fit_test", simulated]), \
            contextlib.redirect_stdout(io.StringIO()):
        live.main()
    doc = fetch(phase/"diagnosed.json")
    evidence = fetch(fake/"reports"/"preflight.json", doc["files"]["preflight.json"])
    training = fetch(fake/"reports"/"training.json", doc["report"])
    metadata = fetch(fake/"reports"/"fit-records.json", doc["files"]["fit-records.json"])
    check(doc["resource_test"] == simulated and doc["complete"] and metadata == {"case": 1}
          and training["created"] and training["files"] == doc["files"] and
          evidence["supplemental_synthetic"]["resourcetest1"]["sha"] == simulated,
          "bound reports")
    return True


def main():
    s, d, rev = location()
    check(len(sys.argv) == 1, "fixed simulation")
    allow_only(d, s/"run1", [])
    out = s/"probes"/"resourcetest1"
    out.mkdir(mode=0o700)
    info = dict(start=date(), code=rev, sources=sources(), formal_data=False)
    info.update(exercise(out), entry=entry(out, rev), end=date(), success=True)
    print("receipt", record(out/"receipt.json", info), flush=True)


if __name__ == "__main__":
    main()
