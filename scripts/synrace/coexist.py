"""只替换排队和资源采样。旧训练子进程保留原代码、登记版本、分区及种子。"""
from __future__ import annotations

import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import (NEURAL, ROOT, check, date, fetch, filehash, label,
                     private, record)
from .corpus import inventory
from .dispatch import queues, target, validate
from .gpu_guard import Guard, baseline, classify, history, measure, sm_usage
from .recording import check_record, location, sources

FIT = "0fe179804e2fae7a0e514027c798044c1cb342bd"
PREP = "d7c3576660e33c0b247d63a2a719601e3f79da1754a3b29b5f70a42efb8bbdc7"
SLOTS = ("0", "1")
CAP = ("import runpy,torch; torch.cuda.set_per_process_memory_fraction(0.08,0); "
       "runpy.run_module('synrace.process',run_name='__main__',alter_sys=True)")


def prior(work, pre, root):
    for name, h in pre["sources"].items():
        p = root/name
        check(p.resolve() == p and p.is_file() and filehash(p) == h, "training source: "+name)
    check(set(pre["sources"]) == {str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()},
          "old worker code directory")
    check(pre["code"] == FIT and len(pre["sets"]) == 36, "old receipt")
    check(not any((work/k).exists() for k in ("pred", "blind", "fitted.json")), "phase")
    cpu, gpu = queues()
    present = {p for p in (work/"fit").glob("*/*") if p.is_dir()}
    required = {work/"fit"/label(t, b)/a for t, b, a in cpu}
    check(present == required and len(required) == 36, "not CPU-only")
    frozen = {}
    for t, b, a in cpu:
        key = label(t, b)
        folder = work/"fit"/key/a
        for part, item in pre["sets"][key].items():
            p = work/"sets"/key/(part+".json")
            private(p, 0o400)
            check(filehash(p) == item["sha"], "prepared batch")
        check(fetch(folder/"exit.json")["status"] == 0, "classic exit")
        wanted = target("fit", t, b, a, FIT, "", pre["sets"][key])
        check(validate(folder, wanted)["tried"] == 176, "classic integrity")
        frozen[key] = filehash(folder/"done.json")
    check(len(gpu) == len(set(gpu)) == 216, "neural queue")
    return frozen, gpu


def handoff(s, pre, root, grants):
    work = s/"run1"
    cpu, gpu = prior(work, pre, root)
    check(not (s/"logs"/"fit05e.exit").exists(), "controller exited early")
    # 再次检查实时进程，若已变空闲则由原控制器接手。
    sm = sm_usage()
    live = measure()["cards"]
    check(all(live[d]["apps"] for d in SLOTS) and any(g and
          list(live[d]["apps"]) == [g["pid"]] and live[d]["free"] >= 64000 and
          0 <= sm[d].get(g["pid"], 101) <= 100
          for d, g in grants.items()), "window expired")
    h = record(work/"STOP", dict(purpose="resource handoff", created=date(), prepared=PREP))
    end = time.monotonic()+90
    while time.monotonic() < end and not (s/"logs"/"fit05e.exit").exists():
        time.sleep(1)
    check((s/"logs"/"fit05e.exit").read_text().strip() == "1" and
          (s/"logs"/"fit05e.log").read_text().rstrip().endswith("ValueError: dispatch paused"),
          "not a clean wait-state handoff")
    lock = (work/"fit"/"dispatch.lock").open("r+")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    check((cpu, gpu) == prior(work, pre, root), "new job during handoff")
    check(filehash(work/"STOP") == h, "stop identity")
    return lock, h, cpu, gpu


def submit(root, work, pre, job, dev, evidence):
    t, b, alg = job
    folder = work/"fit"/label(t, b)/alg
    folder.mkdir(mode=0o700)
    token = record(folder/"assignment.json", target("fit", t, b, alg, FIT, dev,
                                                    pre["sets"][label(t, b)]))
    record(folder/"resources.json", evidence)
    path = os.environ["PYTHONPATH"].split(os.pathsep)
    check(path[0] == str(ROOT/"scripts"), "module routing")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=dev, CODE=str(root), REV=FIT,
               PYTHONPATH=os.pathsep.join([str(root/"scripts")]+path[1:]))
    args = ["-c", CAP] if evidence["shared"] else ["-m", "synrace.process"]
    cmd = [sys.executable, "-B", *args, "fit", t, str(b), alg, token]
    with (folder/"process.log").open("xb") as log:
        p = subprocess.Popen(cmd, cwd=root, env=env, stdin=subprocess.DEVNULL,
                             stdout=log, stderr=subprocess.STDOUT)
    return p


def accept(work, pre, job, device, code):
    t, b, alg = job
    folder = work/"fit"/label(t, b)/alg
    record(folder/"exit.json", dict(status=code, end=date()))
    check(code == 0, f"worker failed {job} {code}")
    spec = target("fit", t, b, alg, FIT, device, pre["sets"][label(t, b)])
    receipt = validate(folder, spec)
    check(receipt["gpu_name"] == "NVIDIA RTX 6000D", "GPU model")
    return filehash(folder/"done.json")

def run_queue(jobs, grants, launch, verify, sample, log, pause, wait=time.sleep):
    guards = {i: Guard(grants[i]) for i in SLOTS}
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
                          info["min_free"] >= 64000 and not guards[dev].veto,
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
                    if pid in c["apps"]:
                        info["observed"] += 1
                        info["max_mib"] = max(info["max_mib"], c["apps"][pid])
                slots, evidence = guards[dev].capacity(now, c, owned, sm[dev])
                capacities[dev] = (max(0, slots-len(owned)), evidence)
            log(dict(ts=now, capacity=capacities))
            if trial and not active and any(g.absent for g in guards.values()) and not any(
                    limits > 0 and proof["shared"] for limits, proof in capacities.values()):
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
                        p = launch(job, dev, dict(proof, index=dev, scheduler="shared",
                                   pilot=trial, training_version=FIT, at=now))
                        active[p] = dict(job=job, index=cursor, card=dev, trial=trial,
                                         shared=proof["shared"], observed=0, max_mib=0,
                                         min_free=proof["free_mib"])
                        log(dict(at=date(), start=cursor, job=job, gpu=dev, shared=proof["shared"]))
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
    check(len(closed) == len(jobs) and sorted(i["index"] for i in closed) == list(range(len(jobs))),
          "scheduler coverage")
    return trial_report, closed


def collect():
    return measure(), sm_usage()


def main():
    s, d, rev = location()
    mock, = sys.argv[1:]
    checks = fetch(s/"probes"/"sharetest1"/"receipt.json", mock)
    check(checks["code"] == rev and checks["sources"] == sources() and checks["ok"]
          and checks["formal_data"] is False, "scheduler mock")
    work = s/"run1"
    check(os.nice(0) >= 10 and os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID", "resources")
    pre = check_record(s, "prepared", PREP)
    root = ROOT.parent/("c-"+FIT)
    inventory(d)
    seen = history(s/"logs"/"gpuwindow05e.log")
    grants = {k: baseline(seen, k, time.time()) for k in SLOTS}
    check(any(grants.values()), "no 10 minute baseline")
    out = work/"share"
    out.mkdir(mode=0o700)
    admitted = record(out/"window.json", seen)
    doc = dict(controller=rev, source=sources(), training=FIT, mock=mock, prepared=PREP,
               baseline=admitted, start=date(), grants=grants)
    record(out/"start.json", doc)
    lock, h, cpu, gpu = handoff(s, pre, root, grants)
    with lock, (out/"monitor.jsonl").open("x") as handle:
        def log(data):
            print(json.dumps(data, separators=(",", ":")), file=handle, flush=True)
            if "ts" not in data:
                print(data, flush=True)
        def launch(job, dev, evidence):
            return submit(root, work, pre, job, dev, evidence)
        def verify(job, dev, status):
            return accept(work, pre, job, dev, status)
        def pause():
            return (out/"PAUSE").exists() or filehash(work/"STOP") != h
        pilot, tasks = run_queue(gpu, grants, launch, verify, collect, log, pause)
        check(sum(1 for item in tasks if item["job"][2] in NEURAL) == 216, "final neural jobs")
        check(filehash(work/"STOP") == h, "original STOP changed")
        for key, expected in cpu.items():
            check(filehash(work/"fit"/key/"classic"/"done.json") == expected, "classic changed")
        inventory(d)
        doc.update(cpu=cpu, pilot=pilot, jobs=tasks, stop=h, finished=date(),
                   sampling_sha=filehash(out/"monitor.jsonl"))
        print("shared receipt", record(out/"finished.json", doc), flush=True)
        (work/"STOP").rename(out/"stop-at-handoff.json")


if __name__ == "__main__":
    main()
