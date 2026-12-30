"""只用原服务器的隔离目录，检验低载条件、跨段回放、接续与归档。"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
from copy import deepcopy
from unittest.mock import patch

from . import ledger, spare
from . import spare_ledger as audit
from . import spare_segments as runner
from .coexist import FIT, SLOTS
from .common import allow_only, check, date, digest, encode, fetch, filehash, label, record, write
from .dispatch import queues
from .lane import Lane
from .ledger import INITIAL, SECOND, manifest_head
from .recording import location, sources
from .segment_queue import loop
from .segment_test import ORIG, reject

NEW = {d: [str(80+int(d)), [198, "9500"]] for d in SLOTS}
SAVED = {d: dict(cuts=int(d), retired=True) for d in SLOTS}


def card(a=None, load=5, single=5):
    apps = {a[0]: 12000} if a else {}
    return dict(anchor=a, free=70100, use=load, apps=apps, early=apps.copy(),
                single=single if a else None)


def feed(lane, i, a=NEW["0"], **kv):
    return lane.sample(i*4, card(a, **kv), {}, {a[0]: 5} if a else {})


def rules():
    def lane(cuts=0):
        return spare.Spare("0", ORIG, dict(retired=True, cuts=cuts))

    def ok(vals):
        return spare.quiet([(i, card(load=v)) for i, v in enumerate(vals)])

    check(ok([20]*10) and not ok([20]*9+[21]) and ok([90]+[0]*9)
          and not ok([90]+[0]*8), "quiet boundary")
    q = lane()
    for i in range(150):
        feed(q, i)
    check(not q.used, "early authorization")
    reuse = ["80", [198, "9600"]]
    feed(q, 150, reuse)
    check(not q.used and len(q.window) == 1, "pid reuse")
    for old in list(ORIG.values())+[["80", [197, "9600"]]]:
        feed(q, 151, old)
        check(not q.window and not q.used, "old identity or other account")
    for i in range(152, 280):
        feed(q, i)
    feed(q, 285)
    check(len(q.window) == 1, "sample interval")
    for mode in ("late", "peak", "load", "missing", "memory", "cuts"):
        q = lane(3 if mode == "cuts" else 0)
        for i in range(151):
            c = card(NEW["0"])
            if mode == "late" and i >= 120:
                c["use"] = 21
            if mode == "peak" and i < 16:
                c["use"] = 90
            if mode == "load" and i < 120:
                c["use"] = 26
            if mode == "missing" and i > 147:
                c["single"] = "-"
            if mode == "memory" and i == 90:
                c["free"] = 63999
            q.sample(4*i, c, {}, {"80": 5})
        check(not q.used and not q.guard, "premature "+mode)
    q = lane()
    for i in range(151):
        feed(q, i)
    check(q.used and q.guard and not q.sent, "award before dispatch")
    feed(q, 151, reuse)
    check(q.used and not q.guard and not q.cuts, "pre-dispatch loss")
    q = spare.Spare("0", ORIG, q.persist())
    for i in range(154):
        check(not feed(q, i)[0], "reused approval")
    q = lane(2)
    for i in range(153):
        check(feed(q, i)[0] == (i == 152), "low streak")
    q.take(True)
    for i in range(153, 156):
        check(feed(q, i, None)[0] == (2 if i == 155 else 0), "free")
    check(q.persist() == dict(retired=True, cuts=3, used=True), "cut carried")
    both = spare.build(ORIG, SAVED)
    before = dict(ts=10, cards={k: card(NEW[k]) for k in SLOTS})
    before["cards"]["0"]["anchor"] = None
    reads = {NEW[d][0]: NEW[d] for d in SLOTS}
    def who(pid):
        return reads[pid]
    def change(*_):
        reads["80"] = reuse
    with patch.object(spare, "measure", side_effect=lambda: deepcopy(before)), \
            patch.object(spare, "identity", side_effect=who), \
            patch.object(spare.time, "sleep", side_effect=change), \
            patch.object(spare, "probe", return_value={"0": {"80": 8}, "1": {"81": 7}}):
        snap, sm = spare.observe(both)
        check(snap["cards"]["0"]["anchor"] is None and snap["cards"]["1"]["single"] == 7
              and sm["1"]["81"] == 7, "double identity")


def chain(root, rev):
    """前缀 39 份已完成占位，空闲退出旧段，续满 213 份并用两种规则重放。"""
    work = root/"run1"
    logs = root/"logs"
    logs.mkdir(parents=True, mode=0o700)
    (work/"fit").mkdir(parents=True, mode=0o700)
    (work/"fit"/"dispatch.lock").touch()
    (work/"share").mkdir(mode=0o700)
    record(work/"share"/"start.json", {})
    stop = record(work/"STOP", {"fake": True})
    pre = {"sets": {}}

    def unit(job, d, res=None):
        t, b, alg = job
        tag = label(t, b)
        pre["sets"].setdefault(tag, {})
        dest = work/"fit"/tag/alg
        dest.mkdir(parents=True, mode=0o700)
        record(dest/"assignment.json", dict(device=d))
        record(dest/"exit.json", dict(status=0, end="1970-01-01T00:00:00+00:00"))
        record(dest/"fit.json", {})
        if res is not None:
            record(dest/"resources.json", dict(res, training_version=FIT))
        return record(dest/"done.json", dict(tried=(13 if b == 8 else 10) if d else 176,
                                              gpu_name="NVIDIA RTX 6000D"))

    cpu, gpu = queues()
    for job in cpu:
        unit(job, "")
    for job in gpu[:3]:
        unit(job, "0", dict(index="0", shared=True, other_processes=1))
    past = dict(start=1, end=3, stop="no card for 30 minutes", code=SECOND)
    s1 = work/"segments"/"seg001"
    s1.mkdir(parents=True, mode=0o700)
    for tag in ("segmenttest1", audit.TEST_DIR):
        (root/"probes"/tag).mkdir(mode=0o700, parents=True)
    old = record(root/"probes"/"segmenttest1"/"receipt.json",
                 dict(code=audit.ORIGINAL, ok=True, sources={}, formal_data=False))
    token = record(root/"probes"/audit.TEST_DIR/"receipt.json",
                   dict(code=rev, sources=sources(), ok=True, formal_data=False))
    current = [1000]
    clock = lambda: current[0]
    pending, done = {}, {}

    def observe(lanes):
        cards = {d: card(NEW[d]) for d in SLOTS}
        if clock() >= 1650:
            cards["1"] = card()
        for pid, p in pending.items():
            c = cards[p.device]
            c["apps"][pid] = c["early"][pid] = 950
        return dict(ts=clock(), cards=cards), {"0": {"80": 5}, "1": {"81": 5}}

    class Fake:
        def __init__(self, device):
            self.pid = 1200+len(done)
            self.device = device
            self.until = clock()+8
            pending[str(self.pid)] = self

        def poll(self):
            if clock() < self.until:
                return None
            del pending[str(self.pid)]
            return 0

    def submit(base, folder, prepared, job, dev, proof):
        done[job] = unit(job, dev, proof)
        return Fake(dev)

    def step(_):
        current[0] += 4

    def call(*args):
        return loop(*args, clock=clock, wait=step)

    def entry(args):
        with patch.object(sys, "argv", ["mock", *args]), contextlib.redirect_stdout(io.StringIO()):
            runner.main()

    def write_log(tag):
        write(logs/(tag+".log"), b"test\n")
        write(logs/(tag+".exit"), b"0\n")

    with patch.object(ledger, "validate", lambda p, spec: fetch(p/"done.json")), \
            patch.object(audit, "first", return_value={}), \
            patch.object(audit, "prior_segment", return_value=past), \
            patch.object(audit, "check_code"), patch.object(audit, "anchors", return_value=ORIG), \
            patch.object(runner, "location", return_value=(root, None, rev)), \
            patch.object(runner, "verify_input", return_value=pre), patch.object(runner, "idle_check"), \
            patch.object(runner, "inventory"), patch.object(runner, "STOP", stop), \
            patch.object(runner, "anchors", return_value=ORIG), patch.object(runner, "loop", call), \
            patch.object(runner, "observe", observe), patch.object(runner, "submit", submit), \
            patch.object(runner, "accept", lambda w, p, j, d, r: done[j]), \
            patch.dict(os.environ, QUEUE_NAME="seg002"):
        initial = manifest_head(ledger.inventory_rows(work, pre), [past], INITIAL)
        head = dict(code=audit.ORIGINAL, source={}, states=INITIAL, origin=ORIG, test=old,
                    previous=record(s1/"prefix.json", initial), test_dir="segmenttest1",
                    window=record(s1/"warm.json", []))
        head["from"] = 3
        # 连续空卡但整卡仍繁忙，旧段只登记原进程已退出。
        lanes = {d: Lane(d, ORIG[d], INITIAL[d]) for d in SLOTS}
        events = []
        for t in (100, 104, 108):
            c = {d: card(load=20) for d in SLOTS}
            cap = {d: lanes[d].sample(t, c[d], {}, {}) for d in SLOTS}
            events.append(dict(ts=t, capacity=cap, owners={"0": [], "1": []}, cards=c,
                               sm={"0": {}, "1": {}}))
        end = dict(reason="idle", next_index=3, start=record(s1/"start.json", head),
                   states={d: q.persist() for d, q in lanes.items()}, jobs=[],
                   observations=write(s1/"monitor.jsonl", b"".join(encode(r) for r in events)))
        end["from"] = 3
        record(s1/"end.json", end)
        write_log("seg001")
        prefix = audit.snapshot(root, pre)
        entry(["inspect"])
        reject(lambda: entry(["run", "bad", token]), "unapproved prefix")
        entry(["run", digest(encode(prefix)), token])
        write_log("seg002")
        chain = audit.snapshot(root, pre)
        check(chain["next_index"] == 216 and len(done) == 213 and
              all(q["used"] for q in chain["states"].values()), "mixed segments")
        s2 = work/"segments"/"seg002"
        events = [json.loads(r) for r in (s2/"monitor.jsonl").read_bytes().splitlines()]
        launch = next(j for j, e in enumerate(events) if "start" in e)
        changed = deepcopy(events)
        changed[launch-1]["cards"]["0"]["anchor"] = None
        reject(lambda: audit.extra_replay(ORIG, prefix["states"], 1, changed), "resource replay")
        changed = deepcopy(events)
        changed[launch]["cycle"] = 77
        reject(lambda: audit.extra_replay(ORIG, prefix["states"], 1, changed), "no admission")
        sha = digest(encode(chain))
        entry(["seal", sha])
        check(fetch(s1.parent/"sealed.json", sha) == chain and
              filehash(s1.parent/"stop-at-handoff.json") == stop and not (work/"STOP").exists(),
              "sealed fake")
    return dict(rows=len(chain["rows"]), suffix=len(done), mixed=True, tamper_rejected=3)


def main():
    s, d, rev = location()
    check(len(sys.argv) == 1, "fixed simulation")
    allow_only(d, s/"run1", [])
    root = s/"probes"/audit.TEST_DIR
    root.mkdir(mode=0o700)
    doc = dict(code=rev, sources=sources(), formal_data=False, start=date())
    rules()
    doc.update(ok=True, tests=chain(root/"fake", rev), end=date())
    print("receipt", record(root/"receipt.json", doc), flush=True)


if __name__ == "__main__":
    main()
