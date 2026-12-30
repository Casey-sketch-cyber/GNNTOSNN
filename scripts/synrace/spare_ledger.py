"""分段清单的向前兼容核对。保留原段的身份依据、回放函数和摘要格式。"""
from __future__ import annotations

import json

from .coexist import SLOTS
from .common import ROOT, check, digest, encode, fetch, filehash
from .continue_fit import check_code
from .lane import anchors
from .ledger import (INITIAL, events, first, hash_map, inventory_rows, last_end, manifest_head,
                     next_head, prior_segment, replay)
from .spare import build

ORIGINAL = "d962628b5bac737be991e58d1783dbf83b9cd7db"
TEST_DIR = "sparetest1"


def extra_replay(origin, states, since, events):
    """新段没有预热。逐项把批准条件与监控记录对上。"""
    lanes = build(origin, states)
    available, active = {}, {}
    last = None
    for r in events:
        if "capacity" in r:
            t = r["ts"]
            check(since < t and (last is None or last < t), "timestamp")
            last = t
            for d in SLOTS:
                owners = set(r["owners"][d])
                candidate = r["cards"][d]["anchor"]
                check(len(owners) == sum(x == d for x in active.values())
                      and (not candidate or candidate[0] not in owners), "owner count")
                n, proof = lanes[d].sample(t, r["cards"][d], owners, r["sm"][d])
                n = max(0, n-len(owners))
                check(r["capacity"][d] == [n, proof], "resource replay")
                available[d] = n
        elif "query_timeout" in r:
            for lane in lanes.values():
                lane.gap(r["at"])
            available = {}
        elif "start" in r:
            d = r["gpu"]
            check(available.get(d, 0) > 0 and r["start"] not in active and
                  r["shared"] == bool(lanes[d].guard) and r["cycle"] == lanes[d].generation,
                  "no admission")
            lanes[d].take(r["trial"])
            active[r["start"]] = d
            available[d] -= 1
        elif "end" in r:
            lane = lanes[active.pop(r["end"])]
            row = r["result"]
            if row["trial"]:
                intact = lane.guard is not None and lane.generation == row["cycle"]
                check(row["resource_pass"] == intact, "trial decision")
                if intact:
                    lane.passed = True
            available = {}
        else:
            raise ValueError("unknown event")
    check(not active, "jobs still running")
    return {k: v.persist() for k, v in lanes.items()}


def snapshot(s, pre, *, archived=False):
    work = s/"run1"
    old = first(work, archived)
    rows = inventory_rows(work, pre)
    base = prior_segment(work, old, rows[36:])
    head = manifest_head(rows, [base], INITIAL)
    root = work/"segments"
    dirs = sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []
    extension = False
    for i, p in enumerate(dirs, 1):
        tag = f"seg{i:03d}"
        check(p.name == tag and p.resolve() == p and
              head["segments"][-1]["stop"] != "complete", "segment directory")
        start, end = fetch(p/"start.json"), fetch(p/"end.json")
        check(end["reason"] in ("complete", "idle", "deadline", "pause"), "forbidden stop")
        check(digest(encode(fetch(p/"prefix.json"))) == start["previous"] and
              start["window"] == filehash(p/"warm.json") and
              end["start"] == filehash(p/"start.json") and
              end["observations"] == filehash(p/"monitor.jsonl"), "segment hashes")
        check(start["origin"] == anchors(s, old), "changed anchor")
        extra = start["test_dir"] == TEST_DIR
        if extra:
            check(i > 1 and head["segments"][-1]["stop"] == "idle" and
                  head["segments"][1]["code"] == ORIGINAL and
                  (extension or head["next_index"] <= 166) and
                  fetch(p/"warm.json") == [] and start["code"] == start.get("spare"),
                  "unexpected standby")
            extension = True
        else:
            check(not extension and start["test_dir"] == "segmenttest1" and
                  start["code"] == ORIGINAL, "bad original segment")
        check_code(ROOT.parent/("c-"+start["code"]), start["source"])
        mock = fetch(s/"probes"/start["test_dir"]/"receipt.json", start["test"])
        check(mock["code"] == start["code"] and mock["sources"] == start["source"]
              and mock["ok"] and not mock["formal_data"], "segment simulation")
        n, entries = events(work, p, rows[36:], head["next_index"])
        check(n == end["next_index"]-head["next_index"] and end["jobs"] == entries,
              "segment records")
        with (p/"monitor.jsonl").open("rb") as log:
            events_iter = (json.loads(row) for row in log)
            if extra:
                state = extra_replay(start["origin"], start["states"], last_end(head), events_iter)
            else:
                state = replay(start["origin"], start["states"], fetch(p/"warm.json"),
                               last_end(head), events_iter)
        check(state == end["states"], "end states")
        check((s/"logs"/(tag+".exit")).read_bytes() == b"0\n", "segment process exit")
        ledger = dict(evidence=hash_map(p, ("prefix.json", "start.json", "warm.json",
                                           "monitor.jsonl", "end.json")),
                      logs=hash_map(s/"logs", (tag+".log", tag+".exit")))
        head = next_head(rows, head, start, end, ledger)
    check(len(head["rows"]) == len(rows), "units not in ledger")
    return head
