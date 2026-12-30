"""首个共用单元训练有效，资源未过。保留原始现场，只接续尚未派发的后缀。"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .coexist import FIT, PREP, SLOTS, accept, submit
from .common import ROOT, check, date, digest, fetch, filehash, label, private, record
from .corpus import inventory
from .dispatch import queues, target, validate
from .gpu_guard import classify, measure
from .recording import check_record, location, sources
from .resource_pair import CheckedGuard, admission, collect, load_window

OLD = "5fcdc19335e1d0a04255034ac6d8f50b416b6fa8"
PREFIX = "1e74c7117bbabb32ed2cca234c9342c922ca319c2047863b29e528777bb9dbe2"
STOP = "2cc3117a9525aba231275ffee696a8ef17adf08fb2b89469a998868eb1ee6006"
EVIDENCE = {
    "share/start.json": "1151263938fada2d3dba26ea276dd42c26cd12ade252f15f90c7a297c9e59442",
    "share/window.json": "499999cf3bbb7aa6613ebf68b70664fdf17779d773d2bf61b6f3c4afde10ce6e",
    "share/monitor.jsonl": "0f9fd770dd0189cecebe9af43ba7b714e131b124fbcd8604f28855a70820282b",
    "fit/M-8/gcn/done.json": "fb69302b7912917c0e32a61f3a1685a7e11703ef94ee8f677a0a4d05ce3bba4f",
    "fit/M-8/gcn/exit.json": "8f58d0216b73594039645bb82fabfd88a62f254ecbc111bb4cfb27a67a427ed4",
    "fit/M-8/gcn/resources.json": "968855c34df3c18ade7d77ae20b3ea41cab5657c4663c36a025189be8e3857b8",
}
ORIGINAL_LOGS = {
    "fit05e.log": "483648c89a2d4aab0912f48cb3d620ce526354f7d7bcf95a2d9fffdac167dfbc",
    "cofit05e.log": "e871261c7a23d84f4579e1aeee7475a2d26d44452b8fda5e06971546aad6a5d8",
}


def check_code(root, expected):
    check({str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()} == set(expected),
          "pinned directory")
    for name, h in expected.items():
        p = root/name
        check(p.resolve() == p and p.is_file() and filehash(p) == h, "legacy source: "+name)


def previous(work, archived=False):
    for name, h in EVIDENCE.items():
        check(filehash(work/name) == h, "old trial: "+name)
    for name, h in ORIGINAL_LOGS.items():
        p = work.parent/"logs"/name
        check(filehash(p) == h and p.with_suffix(".exit").read_bytes() == b"1\n", "old exit")
    check(not (work/"share"/"finished.json").exists(), "unexpected shared success")
    prior = fetch(work/"share"/"start.json")
    check(prior["controller"] == OLD and prior["prepared"] == PREP and prior["training"] == FIT
          and prior["baseline"] == EVIDENCE["share/window.json"], "old start")
    check_code(ROOT.parent/("c-"+OLD), prior["source"])
    mock = fetch(work.parent/"probes"/"sharetest1"/"receipt.json", prior["mock"])
    check(mock["code"] == OLD and mock["ok"] and mock["sources"] == prior["source"], "old test")
    stop = work/"share2"/"stop-at-handoff.json" if archived else work/"STOP"
    check(filehash(stop) == STOP and fetch(stop)["prepared"] == PREP, "STOP")
    return prior


def files(work, jobs):
    dirs = [work/"fit"/label(t, b)/a for t, b, a in jobs]
    items = {}
    for p in dirs:
        for name in ("assignment.json", "exit.json", "done.json", "fit.json"):
            private(p/name, 0o400)
            items[str((p/name).relative_to(work))] = filehash(p/name)
        check(fetch(p/"exit.json")["status"] == 0, "exit status")
    check(len(items) == 148, "prefix size")
    return digest(json.dumps(items, sort_keys=True, separators=(",", ":")).encode())


def verify_prefix(work, pre, expected=PREFIX):
    cpu, gpu = queues()
    jobs = cpu+gpu[:1]
    check(len(cpu) == 36 and len(gpu) == len(set(gpu)) == 216 and gpu[0] == ("M", 8, "gcn")
          and gpu[1] == ("R", 8, "sage"), "queue shape")
    entries = {p for p in (work/"fit").glob("*/*") if p.is_dir()}
    check(entries == {work/"fit"/label(t, b)/a for t, b, a in jobs}, "wrong handoff contents")
    check(files(work, jobs) == expected, "prefix digest")
    classic = {}
    for t, b, alg in jobs:
        tag = label(t, b)
        p = work/"fit"/tag/alg
        for part, row in pre["sets"][tag].items():
            f = work/"sets"/tag/(part+".json")
            private(f, 0o400)
            check(filehash(f) == row["sha"], "input")
        dev = "" if alg == "classic" else "0"
        spec = target("fit", t, b, alg, FIT, dev, pre["sets"][tag])
        result = validate(p, spec)
        if alg == "classic":
            check(result["tried"] == 176, "classic count")
            classic[tag] = filehash(p/"done.json")
        else:
            check(result["tried"] == 13 and result["gpu_name"] == "NVIDIA RTX 6000D",
                  "first worker")
    return classic, gpu[1:]


def idle_check():
    for path in Path("/proc").glob("[0-9]*"):
        try:
            if path.stat().st_uid == os.getuid() and path.name != str(os.getpid()):
                cmd = (path/"cmdline").read_bytes().split(b"\0")
                if cmd and Path(os.fsdecode(cmd[0])).name.startswith("python"):
                    check(not any(b"synrace.process" in word or word in
                              (b"synrace.launch", b"synrace.coexist", b"synrace.continue_fit")
                              for word in cmd), "worker or supervisor still active")
        except (FileNotFoundError, ProcessLookupError):
            continue
    raw = measure()["cards"]
    for row in raw.values():
        for pid in row["apps"]:
            check((Path("/proc")/pid).stat().st_uid != os.getuid(), "own GPU process")
    return raw


def run_queue(jobs, grants, launch, verify, sample, log, pause, wait=time.sleep):
    guards = {i: CheckedGuard(grants[i]) for i in SLOTS}
    active, closed, problems = {}, [], []
    cursor = misses = 0
    trial = True
    trial_report = {}
    hold_since = None
    while active or cursor < len(jobs):
        for proc, info in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del active[proc]
            job, dev = info["job"], info["card"]
            try:
                h = verify(job, dev, rc)
                if info["trial"]:
                    check(info["observed"] > 0 and 0 < info["max_mib"] <= 8192 and
                          info["min_free"] >= 64000 and not guards[dev].veto and not guards[dev].absent,
                          "first job resource check")
                    trial_report = info.copy()
                    trial = False
                closed.append(dict(info, done=h))
                log(dict(at=date(), end=info["index"], completed=len(closed), trial=info["trial"]))
            except Exception as e:
                problems.append(str(e))
        try:
            if pause() and "pause" not in problems:
                problems.append("pause")
        except Exception as e:
            problems.append("pause marker: "+repr(e))
        if not active and (problems or cursor == len(jobs)):
            break
        try:
            snap, sm = sample()
            misses = 0
            now, cards = snap["ts"], snap["cards"]
            capacities = {}
            for dev in SLOTS:
                owned = {str(p.pid): p for p, i in active.items() if i["card"] == dev}
                c = cards[dev]
                status = classify(c, owned)
                if status == "normal" and any(c["early"].get(pid, 0) > 8192 for pid in owned):
                    status = "oversize"
                if status == "emergency":
                    for child in owned.values():
                        if child.poll() is None:
                            child.terminate()
                    problems.append("low free memory, stopped own workers")
                elif status == "oversize":
                    problems.append("worker memory ceiling")
                for pid, p in owned.items():
                    info = active[p]
                    info["min_free"] = min(info["min_free"], c["free"])
                    reading = sm[dev].get(guards[dev].grant["pid"]) if info["shared"] else None
                    info["measures"] += 1
                    info["numeric"] += int(type(reading) is int)
                    info["dash"] += int(reading == "-")
                    if pid in c["apps"] or pid in c["early"]:
                        info["observed"] += 1
                        info["max_mib"] = max(info["max_mib"], c["early"].get(pid, 0),
                                              c["apps"].get(pid, 0))
                slots, evidence = guards[dev].capacity(now, c, owned, sm[dev])
                capacities[dev] = (max(0, slots-len(owned)), evidence)
            log(dict(ts=now, capacity=capacities))
            if trial and not active and any(g.absent for g in guards.values()) and all(
                    g.absent or g.veto or not g.grant for g in guards.values()):
                for guard in guards.values():
                    guard.veto = True
                trial = False
                trial_report = {"idle_only": True}
            if not problems:
                order = sorted(SLOTS, key=lambda i: (capacities[i][1]["shared"],
                               grants[i]["mean"] if grants[i] else 101, i))
                for dev in order:
                    available, proof = capacities[dev]
                    if trial and (active or not proof["shared"]):
                        continue
                    for _ in range(min(available, len(jobs)-cursor)):
                        job = jobs[cursor]
                        p = launch(job, dev, dict(proof, index=dev, scheduler="shared-resume",
                                   pilot=trial, training_version=FIT, at=now))
                        guards[dev].clean = 0
                        active[p] = dict(job=job, index=cursor+1, card=dev, trial=trial,
                                         shared=proof["shared"], observed=0, max_mib=0,
                                         min_free=proof["free_mib"], measures=0, numeric=0, dash=0)
                        log(dict(at=date(), start=cursor+1, job=job, gpu=dev, shared=proof["shared"]))
                        cursor += 1
                        if trial:
                            break
            if not active:
                hold_since = now if hold_since is None else hold_since
                if now-hold_since >= 1800:
                    problems.append("blocked for 30 minutes")
            else:
                hold_since = None
        except subprocess.TimeoutExpired:
            for guard in guards.values():
                guard.gap()
            misses += 1
            log(dict(at=date(), query_timeout=misses))
            if misses >= 3:
                problems.append("monitor timeout")
        except Exception as e:
            problems.append(repr(e))
        if problems:
            log(dict(at=date(), draining=problems[:5]))
        if active or cursor < len(jobs):
            wait(2.5)
    check(not problems, " | ".join(problems[:5]))
    check(len(closed) == len(jobs) and sorted(i["index"] for i in closed) ==
          list(range(1, len(jobs)+1)),
          "scheduler coverage")
    return trial_report, closed



def main():
    s, d, rev = location()
    mock, = sys.argv[1:]
    checks = fetch(s/"probes"/"sharetest2"/"receipt.json", mock)
    check(checks["code"] == rev and checks["sources"] == sources() and checks["ok"]
          and checks["formal_data"] is False, "scheduler mock")
    work = s/"run1"
    out = work/"share2"
    root = ROOT.parent/("c-"+FIT)
    check(os.nice(0) >= 10 and os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID", "resources")
    with (work/"fit"/"dispatch.lock").open("r+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        check(not any((work/k).exists() for k in ("pred", "blind", "fitted.json", "share2",
              "share/PAUSE")), "phase")
        pre = check_record(s, "prepared", PREP)
        check(pre["code"] == FIT and len(pre["sets"]) == 36, "original prepare")
        check_code(root, pre["sources"])
        inventory(d)
        old = previous(work)
        cpu, gpu = verify_prefix(work, pre)
        now = idle_check()
        window = load_window(s/"logs")
        grants = admission(window, old["grants"], time.time())
        check(any((not now[k]["apps"] and now[k]["free"] >= 64000 and now[k]["use"] <= 10)
                  or (g and list(now[k]["apps"]) == [g["pid"]] and now[k]["free"] >= 64000)
                  for k, g in grants.items()), "no eligible device")
        out.mkdir(mode=0o700)
        doc = dict(controller=rev, source=sources(), training=FIT, mock=mock, prepared=PREP,
                   baseline=record(out/"window.json", window), start=date(), grants=grants,
                   prefix=PREFIX, previous=OLD, old_evidence=EVIDENCE, old_logs=ORIGINAL_LOGS,
                   first_training=True, first_resource_pass=False, stop=STOP, cpu=cpu)
        record(out/"start.json", doc)
        with (out/"monitor.jsonl").open("x") as handle:
            def log(data):
                print(json.dumps(data, separators=(",", ":")), file=handle, flush=True)
                if "ts" not in data:
                    print(data, flush=True)
            def launch(job, dev, evidence):
                return submit(root, work, pre, job, dev, evidence)
            def verify(job, dev, status):
                return accept(work, pre, job, dev, status)
            def pause():
                return (out/"PAUSE").exists() or (work/"share"/"PAUSE").exists() or (
                        filehash(work/"STOP") != STOP)
            pilot, tasks = run_queue(gpu, grants, launch, verify, collect, log, pause)
        check(len(tasks) == 215 and not pause(), "end of handoff")
        previous(work)
        check(files(work, queues()[0]+queues()[1][:1]) == PREFIX, "prefix changed")
        inventory(d)
        doc.update(pilot=pilot, jobs=tasks, finished=date(),
                   sampling_sha=filehash(out/"monitor.jsonl"))
        print("continuation receipt", record(out/"finished.json", doc), flush=True)
        check(not (out/"stop-at-handoff.json").exists(), "already archived")
        (work/"STOP").rename(out/"stop-at-handoff.json")


if __name__ == "__main__":
    main()
