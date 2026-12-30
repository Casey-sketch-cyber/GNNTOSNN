"""在服务器检视并核准连续前缀、启动一段，或交还全部已完成结果。"""
from __future__ import annotations

import fcntl
import json
import os
import sys
import time

from .coexist import FIT, PREP, SLOTS, accept, submit
from .common import ROOT, check, digest, encode, fetch, filehash, private, record
from .continue_fit import STOP, check_code, idle_check
from .corpus import inventory
from .dispatch import queues
from .lane import Lane, anchors, observe, warm
from .ledger import last_end, snapshot
from .recording import check_record, location, sources
from .segment_queue import END, loop

TEST_DIR = "segmenttest1"


def verify_input(s):
    work = s/"run1"
    check(not any((work/f).exists() for f in ("fitted.json", "pred", "blind", "diagnosed.json",
               "share/PAUSE", "share2/PAUSE", "segments/PAUSE")), "wrong phase or paused")
    pre = check_record(s, "prepared", PREP)
    check(pre["code"] == FIT and len(pre["sets"]) == 36, "training version")
    check_code(ROOT.parent/("c-"+FIT), pre["sources"])
    for group, batch in pre["sets"].items():
        for phase, info in batch.items():
            f = work/"sets"/group/(phase+".json")
            private(f, 0o400)
            check(filehash(f) == info["sha"], "package hash")
    return pre


def run(s, d, rev, head, pre, token):
    work = s/"run1"
    mock = fetch(s/"probes"/TEST_DIR/"receipt.json", token)
    check(mock["code"] == rev and mock["sources"] == sources() and mock["ok"] and
          not mock["formal_data"], "controller simulation")
    check(time.time() < END and head["segments"][-1]["stop"] != "complete", "closed phase")
    origin = anchors(s, fetch(work/"share"/"start.json"))
    lanes = {k: Lane(k, origin[k], head["states"][k]) for k in SLOTS}
    start = head["next_index"]
    jobs = queues()[1]
    check(1 <= start <= len(jobs), "next job")
    tag = f"seg{len(head['segments']):03d}"
    check(os.environ["QUEUE_NAME"] == tag, "session tag")
    packets = warm(s, last_end(head), time.time())
    for r in packets:
        for slot, lane in lanes.items():
            lane.sample(r["ts"], r["cards"][slot], {}, {}, warm_only=True)
    base = work/"segments"
    base.mkdir(mode=0o700, exist_ok=True)
    check(base.resolve() == base, "segment path")
    out = base/tag
    out.mkdir(mode=0o700)
    signed = record(out/"prefix.json", head)
    begin = dict(code=rev, source=sources(), previous=signed, states=head["states"], time=time.time(),
                 window=record(out/"warm.json", packets), origin=origin, test=token, test_dir=TEST_DIR)
    begin["from"] = start
    start_hash = record(out/"start.json", begin)
    legacy = ROOT.parent/("c-"+FIT)
    with (out/"monitor.jsonl").open("x") as handle:
        def log(r):
            print(json.dumps(r, separators=(",", ":")), file=handle, flush=True)
            if "capacity" not in r:
                print({k: v for k, v in r.items() if k != "result"}, flush=True)

        def paused():
            check(filehash(work/"STOP") == STOP, "STOP changed")
            return any((p/"PAUSE").exists() for p in (out, base, work/"share", work/"share2"))

        def launch(job, dev, proof):
            proof.update(training_version=FIT)
            return submit(legacy, work, pre, job, dev, proof)

        def verify(job, dev, rc):
            return accept(work, pre, job, dev, rc)

        try:
            why, rows = loop(jobs, start, lanes, lambda: observe(origin), launch, verify, log, paused)
        except Exception as exc:
            record(out/"end.json", dict(reason="error", message=str(exc), start=start_hash,
                                         time=time.time(), observations=filehash(out/"monitor.jsonl")))
            raise
    inventory(d)
    check(filehash(work/"STOP") == STOP and filehash(out/"prefix.json") == signed,
          "legacy state changed")
    receipt = dict(start=start_hash, reason=why, time=time.time(), next_index=start+len(rows),
                   jobs=rows, states={k: v.persist() for k, v in lanes.items()},
                   observations=filehash(out/"monitor.jsonl"))
    receipt["from"] = start
    print("segment", tag, why, start+len(rows), record(out/"end.json", receipt), flush=True)


def main():
    s, d, rev = location()
    mode, *args = sys.argv[1:]
    check(os.nice(0) >= 10 and os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID", "resources")
    work = s/"run1"
    with (work/"fit"/"dispatch.lock").open("r+") as fp:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        idle_check()
        inventory(d)
        pre = verify_input(s)
        head = snapshot(s, pre)
        sha = digest(encode(head))
        print("prefix", sha, len(head["rows"]), "next", head["next_index"],
              "segments", len(head["segments"]), "state", head["states"], flush=True)
        if mode == "inspect" and not args:
            return
        check(args and args[0] == sha, "unapproved prefix")
        if mode == "run" and len(args) == 2:
            run(s, d, rev, head, pre, args[1])
        elif mode == "seal" and len(args) == 1:
            check(head["next_index"] == 216 and head["segments"][-1]["stop"] == "complete",
                  "not all jobs completed")
            out = work/"segments"
            check(not (out/"stop-at-handoff.json").exists(), "archived")
            check(record(out/"sealed.json", head) == sha, "manifest")
            (work/"STOP").rename(out/"stop-at-handoff.json")
            print("handoff", sha, flush=True)
        else:
            raise ValueError("invalid command")


if __name__ == "__main__":
    main()
