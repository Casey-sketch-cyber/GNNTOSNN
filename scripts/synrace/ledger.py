"""仅利用已完成的连续单元及不可覆盖的分段凭据生成接续清单。"""
from __future__ import annotations

from datetime import datetime
import json

from .common import ROOT, check, digest, encode, fetch, filehash, label, private
from .continue_fit import (EVIDENCE, FIT, OLD, ORIGINAL_LOGS, PREFIX, PREP, STOP, check_code,
                           files)
from .dispatch import queues, target, validate
from .lane import ANCHOR, Lane, anchors
from .resource_pair import admission
from .coexist import SLOTS

SECOND = "8003763da3c01da348f962e5679cb83217a35eae"
TEST2 = "575387a84e4b73072ec0e8c517e06a7f053cc3ae12e91a265b62c1511f620ffb"
INITIAL = {d: {"cuts": 0, "retired": False} for d in SLOTS}


def hash_map(directory, names):
    out = {}
    for name in names:
        path = directory/name
        check(path == path.resolve() and path.is_file() and path.stat().st_nlink == 1, "evidence")
        out[name] = filehash(path)
    return out


def inventory_rows(work, pre):
    cpu, gpu = queues()
    present = {p for p in (work/"fit").glob("*/*") if p.is_dir()}
    length = len(present)-36
    check(1 <= length <= 216, "prefix count")
    jobs = cpu+gpu[:length]
    check(present == {work/"fit"/label(t, b)/a for t, b, a in jobs}, "discontinuous prefix")
    rows = []
    for t, b, alg in jobs:
        key = label(t, b)
        folder = work/"fit"/key/alg
        names = ["assignment.json", "fit.json", "done.json", "exit.json"]
        if alg != "classic":
            names.append("resources.json")
        for name in names:
            check((folder/name).is_file(), "partial unit")
            private(folder/name, 0o400)
        check(fetch(folder/"exit.json")["status"] == 0, "nonzero exit")
        device = fetch(folder/"assignment.json")["device"]
        check(device == "" if alg == "classic" else device in SLOTS, "device")
        wanted = target("fit", t, b, alg, FIT, device, pre["sets"][key])
        done = validate(folder, wanted)
        check(done["tried"] == (176 if alg == "classic" else (13 if b == 8 else 10)), "count")
        if device:
            check(done["gpu_name"] == "NVIDIA RTX 6000D", "card")
            res = fetch(folder/"resources.json")
            check(res["training_version"] == FIT and res["index"] == device and
                  res["other_processes"] == int(res["shared"]), "resource binding")
        rows.append(dict(job=[t, b, alg], device=device, hashes=hash_map(folder, names),
                         end=fetch(folder/"exit.json")["end"]))
    return rows


def first(work, archived):
    check(hash_map(work, EVIDENCE) == EVIDENCE and not (work/"share"/"finished.json").exists(),
          "first stage")
    check(hash_map(work.parent/"logs", ORIGINAL_LOGS) == ORIGINAL_LOGS, "initial logs")
    for name in ("fit05e", "cofit05e"):
        check((work.parent/"logs"/(name+".exit")).read_bytes() == b"1\n", "original exit")
    old = fetch(work/"share"/"start.json")
    check(old["controller"] == OLD and old["prepared"] == PREP and old["training"] == FIT and
          old["baseline"] == EVIDENCE["share/window.json"], "first controller")
    check_code(ROOT.parent/("c-"+OLD), old["source"])
    mock = fetch(work.parent/"probes"/"sharetest1"/"receipt.json", old["mock"])
    check(mock["code"] == OLD and mock["ok"] and mock["sources"] == old["source"], "first test")
    stop = work/"segments"/"stop-at-handoff.json" if archived else work/"STOP"
    check(filehash(stop) == STOP and fetch(stop)["prepared"] == PREP, "STOP identity")
    check(not (work/"STOP").exists() if archived else not
          (work/"segments"/"stop-at-handoff.json").exists(), "handoff state")
    check(files(work, queues()[0]+queues()[1][:1]) == PREFIX, "original prefix")
    return old


def events(work, path, rows, first_index, *, legacy=False):
    launches, completed, entries = [], set(), []
    inflight = {}
    observed = set()
    drained = False
    with (path/"monitor.jsonl").open("rb") as f:
        for line in f:
            check(not drained, "event after drain")
            item = json.loads(line)
            if "start" in item:
                j = item["start"]
                check(j == first_index+len(launches) and j < len(rows), "noncontiguous start")
                row = rows[j]
                t, b, alg = row["job"]
                res = fetch(work/"fit"/label(t, b)/alg/"resources.json",
                            row["hashes"]["resources.json"])
                check(item["job"] == row["job"] and item["gpu"] == row["device"] and
                      item["shared"] == res["shared"] and
                      res["scheduler"] == ("shared-resume" if legacy else "renewable"),
                      "launch evidence")
                check(not any(v["pilot"] for v in inflight.values()), "pilot overlap")
                if res["shared"]:
                    check(res["free_mib"] >= 64000 and res["use"] <= 30 and res["clean"] >= 3
                          and (res["sm"] == "-" or 0 <= res["sm"] <= 30), "unsafe launch")
                if not legacy:
                    check(item["trial"] == res["pilot"] and item["cycle"] == res["cycle"],
                          "trial evidence")
                inflight[j] = res
                launches.append(j)
            elif "end" in item:
                j = item["end"]
                check(j in inflight and j not in completed and
                      item["completed"] == len(completed)+1, "completion order")
                res = inflight.pop(j)
                if not legacy:
                    entry = item["result"]
                    check(entry["done"] == rows[j]["hashes"]["done.json"] and
                          entry["index"] == j and entry["job"] == rows[j]["job"] and
                          entry["card"] == rows[j]["device"] and entry["trial"] == res["pilot"]
                          and entry["shared"] == res["shared"] and entry["cycle"] == res["cycle"],
                          "completion identity")
                    if entry["trial"] and entry["resource_pass"]:
                        check(entry["observed"] and 0 < entry["max_mib"] <= 8192 and
                              entry["min_free"] >= 64000, "pilot resources")
                    entries.append(entry)
                else:
                    check(item["trial"] == res["pilot"], "previous trial")
                completed.add(j)
            elif "capacity" in item:
                observed.add("observation")
            elif legacy and item.get("draining") == ["blocked for 30 minutes"]:
                check(not inflight, "premature drain")
                drained = True
            else:
                check(1 <= item.get("query_timeout", 0) <= 2, "unrecognized log")
    check(drained == legacy, "missing terminal signal")
    check(not inflight and len(completed) == len(launches) and (observed or not launches),
          "partial event log")
    return len(launches), entries


def prior_segment(work, old, neural):
    out = work/"share2"
    logs = work.parent/"logs"
    check(not (out/"finished.json").exists() and
          (logs/"cofit205e.exit").read_bytes() == b"1\n" and
          (logs/"cofit205e.log").read_text().rstrip().endswith(
              "ValueError: blocked for 30 minutes"), "previous stop reason")
    start = fetch(out/"start.json")
    check(start["controller"] == SECOND and start["stop"] == STOP and
          start["prepared"] == PREP and start["training"] == FIT and start["mock"] == TEST2
          and start["previous"] == OLD and start["old_evidence"] == EVIDENCE and
          start["prefix"] == PREFIX and start["first_resource_pass"] is False, "prior dispatch")
    check_code(ROOT.parent/("c-"+SECOND), start["source"])
    mock = fetch(work.parent/"probes"/"sharetest2"/"receipt.json", TEST2)
    check(mock["code"] == SECOND and mock["sources"] == start["source"] and
          mock["ok"] and not mock["formal_data"], "previous mock")
    data = fetch(out/"window.json", start["baseline"])
    now = max(data["gpu"][-1]["ts"], data["sm"][-1]["ts"])
    grants = admission(data, old["grants"], now)
    check(all(not g or grants[k] == g for k, g in start["grants"].items()), "prior admission")
    n, _ = events(work, out, neural, 1, legacy=True)
    check(n >= 2 and neural[1]["job"] == ["R", 8, "sage"] and
          neural[2]["job"] == ["B2", 8, "gat"], "previous jobs")
    for row in neural[1:1+n]:
        t, b, alg = row["job"]
        res = fetch(work/"fit"/label(t, b)/alg/"resources.json")
        check(not res["shared"] or start["grants"][row["device"]], "prior unauthorized card")
    return dict(code=SECOND, start=1, end=n+1, stop="no card for 30 minutes",
                evidence=hash_map(out, ("window.json", "start.json", "monitor.jsonl")),
                logs=hash_map(logs, ("cofit205e.exit", "cofit205e.log")))


def manifest_head(rows, boundaries, states):
    end = boundaries[-1]["end"]
    return dict(first=EVIDENCE, original_logs=ORIGINAL_LOGS, stop=STOP, prepared=PREP, prefix=PREFIX,
                training=FIT, anchor=ANCHOR, rows=rows[:36+end], segments=list(boundaries),
                next_index=end, states=states)


def next_head(rows, prior, start, end, ledger):
    pos = prior["next_index"]
    check(start["previous"] == digest(encode(prior)) and start["from"] == pos and
          start["states"] == prior["states"] and end["from"] == pos and
          pos <= end["next_index"] <= len(rows)-36, "chain")
    check(end["reason"] in ("complete", "idle", "deadline", "pause"), "stop reason")
    check(end["reason"] != "complete" or end["next_index"] == 216, "premature finish")
    for slot in SLOTS:
        old, new = prior["states"][slot], end["states"][slot]
        check(old["cuts"] <= new["cuts"] <= 3 and (not old["retired"] or new["retired"]),
              "interruption accounting")
    boundary = dict(ledger, start=pos, end=end["next_index"], stop=end["reason"],
                    previous=start["previous"], code=start["code"])
    return manifest_head(rows, prior["segments"]+[boundary], end["states"])


def replay(origin, states, samples, since, events):
    """只用资源日志回放每一次授权和退让。进程号及其所属账号留在服务器。"""
    lanes = {d: Lane(d, origin[d], states[d]) for d in SLOTS}
    for r in samples:
        check(r["ts"] > since, "warmup overlaps training")
        for d in SLOTS:
            lanes[d].sample(r["ts"], r["cards"][d], {}, {}, warm_only=True)
    available, active = {}, {}
    last = None
    for r in events:
        if "capacity" in r:
            t = r["ts"]
            check(last is None or last < t, "timestamp")
            last = t
            for d in SLOTS:
                owners = set(r["owners"][d])
                check(len(owners) == sum(x == d for x in active.values())
                      and origin[d][0] not in owners, "owner count")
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
        check_code(ROOT.parent/("c-"+start["code"]), start["source"])
        mock = fetch(s/"probes"/start["test_dir"]/"receipt.json", start["test"])
        check(mock["code"] == start["code"] and mock["sources"] == start["source"]
              and mock["ok"] and not mock["formal_data"], "segment simulation")
        n, entries = events(work, p, rows[36:], head["next_index"])
        check(n == end["next_index"]-head["next_index"] and end["jobs"] == entries,
              "segment records")
        with (p/"monitor.jsonl").open("rb") as log:
            state = replay(start["origin"], start["states"], fetch(p/"warm.json"),
                           last_end(head), (json.loads(row) for row in log))
        check(state == end["states"], "end states")
        check((s/"logs"/(tag+".exit")).read_bytes() == b"0\n", "segment process exit")
        ledger = dict(evidence=hash_map(p, ("prefix.json", "start.json", "warm.json",
                                           "monitor.jsonl", "end.json")),
                      logs=hash_map(s/"logs", (tag+".log", tag+".exit")))
        head = next_head(rows, head, start, end, ledger)
    check(len(head["rows"]) == len(rows), "units not in ledger")
    return head


def last_end(head):
    return max(datetime.fromisoformat(row["end"]).timestamp() for row in head["rows"])+1
