"""同一监督进程派发相互独立的限定工作包，失败/暂停不覆盖已完成的结果。"""
from __future__ import annotations

from collections import deque
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import time

from .common import (NEURAL, SPLITS, TASKS, TRAD, UNITS, check, date, digest, encode, fetch,
                     filehash, label, private, read, record)


def resources(slot, owned):
    opt = ["nvidia-smi", "-i", slot]
    def query(arg):
        r = subprocess.run(opt+[arg, "--format=csv,noheader,nounits"], check=True,
                           capture_output=True, text=True, timeout=20)
        return [s.strip() for s in r.stdout.splitlines() if s.strip()]
    (line,) = query("--query-gpu=index,name,memory.free,utilization.gpu")
    index, name, free, use = [x.strip() for x in line.split(",")]
    check(index == slot and name == "NVIDIA RTX 6000D", "GPU identity")
    listed = query("--query-compute-apps=pid")
    check(all(z.isdigit() and int(z) > 0 for z in listed), "unknown GPU occupancy")
    active = {int(z) for z in listed}
    foreign = len(active - owned)
    suitable = (foreign == 0 and int(free) >= (16000 if owned else 64000)
                and (bool(owned) or int(use) <= 10))
    return dict(index=slot, name=name, free_mib=int(free), utilization=int(use),
                other_processes=foreign, ok=suitable)


def queues():
    # 先做全部大档任务。逐轮交错架构，避免把耗时项堆到最后。
    cpu, gpu = [], []
    for b in (8, 0, 1, 2, 3, 4, 5, 6, 7):
        for t in TASKS:
            cpu.append((t, b, "classic"))
        for j in range(len(NEURAL)):
            for k, t in enumerate(TASKS):
                gpu.append((t, b, NEURAL[(j + k + b) % len(NEURAL)]))
    return cpu, gpu


def preassign(phase, t, b, alg, sets, fits, graphs):
    tag = label(t, b)
    if phase == "fit":
        return sets[tag]
    return {"graphs": graphs[t], "fit": fits[tag][alg]["sha"]}


def target(phase, t, b, alg, rev, device, inputs):
    return dict(target=[phase, t, b, alg, rev], device=device, inputs=inputs)


def validate(dest, wanted):
    got = fetch(dest/"assignment.json")
    check(got == wanted, "assignment")
    receipt = fetch(dest/"done.json")
    check(receipt["assignment"] == digest(encode(got)) and
          receipt["target"] == got["target"] and receipt["device"] == got["device"]
          and receipt["seconds"] > 0, "completion")
    phase, t, b, alg, _ = got["target"]
    if phase == "fit":
        from .audit_fit import validate_classic, validate_neural
        data = fetch(dest/"fit.json", receipt["sha"])
        tried = (validate_classic(t, b, data, dest) if alg == "classic"
                 else validate_neural(t, b, alg, data, dest))
        check(tried == receipt["tried"], "training count")
    else:
        private(dest/"prediction.json", 0)
        check(receipt["models"] == (3 if alg == "classic" else 5 if b == 8 else 2),
              "model count")
    return receipt


def dispatch(phase, work, rev, slots, per_card, *, sets=None, fits=None, graphs=None):
    check(phase in ("fit", "blind") and 1 <= per_card <= 2 and slots and
          len(set(slots)) == len(slots) and set(slots) <= {"0", "1"}, "assignment bounds")
    root = work/("fit" if phase == "fit" else "pred")
    root.mkdir(exist_ok=(phase == "fit"), mode=0o700)
    lock = (root/"dispatch.lock").open("a")
    fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    cpulist, gpulist = queues()
    cpu, gpu = deque(), deque()
    results = {}
    busy = {}
    nextcheck = {d: 0. for d in slots}
    timeouts = {d: 0 for d in slots}
    total, finished = len(cpulist)+len(gpulist), 0
    def info(job):
        return preassign(phase, *job, sets, fits, graphs)
    def path(job):
        t, b, alg = job
        return root/label(t, b)/alg
    def done(job, dev):
        nonlocal finished
        t, b, alg = job
        wanted = target(phase, *job, rev, dev, info(job))
        receipt = validate(path(job), wanted)
        results.setdefault(label(t, b), {})[alg] = receipt
        finished += 1
        print(date(), "done", phase, finished, total, t, b, alg, receipt["seconds"], flush=True)
    for tasks, pending in ((cpulist, cpu), (gpulist, gpu)):
        for job in tasks:
            if path(job).exists():
                check(phase == "fit" and (path(job)/"done.json").is_file(), "partial unit exists")
                done(job, fetch(path(job)/"assignment.json")["device"])
            else:
                pending.append(job)
    def start(job, dev, mem=None):
        p = path(job)
        p.parent.mkdir(exist_ok=True, mode=0o700)
        p.mkdir(mode=0o700)
        token = record(p/"assignment.json", target(phase, *job, rev, dev, info(job)))
        if mem is not None:
            record(p/"resources.json", mem)
        argv = [sys.executable, "-B", "-m", "synrace.process", phase,
                job[0], str(job[1]), job[2], token]
        with (p/"process.log").open("xb") as handle:
            proc = subprocess.Popen(argv, env=dict(os.environ, CUDA_VISIBLE_DEVICES=dev),
                                    stdout=handle, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        busy[proc] = (job, dev)
        print(date(), "begin", *job, "card="+(dev or "cpu"), flush=True)

    failures = []
    while busy or cpu or gpu:
        for process, (job, dev) in list(busy.items()):
            status = process.poll()
            if status is None:
                continue
            del busy[process]
            record(path(job)/"exit.json", dict(status=status, end=date()))
            if status != 0:
                failures.append(f"worker failed {job}, rc={status}")
                print(failures[-1], flush=True)
            else:
                try:
                    done(job, dev)
                except Exception as exc:
                    failures.append(f"validation failed {job}: {exc}")
                    print(failures[-1], flush=True)
        if failures or (work/"STOP").exists():
            if not busy:
                break
        else:
            try:
                while cpu and sum(d == "" for _, d in busy.values()) < 4:
                    start(cpu.popleft(), "")
                for dev in slots:
                    own = {p.pid for p, (_, d) in busy.items() if d == dev}
                    if not gpu or len(own) >= per_card or time.monotonic() < nextcheck[dev]:
                        continue
                    try:
                        evidence = resources(dev, own)
                    except subprocess.TimeoutExpired:
                        timeouts[dev] += 1
                        print(date(), "GPU query timeout", dev, timeouts[dev], flush=True)
                        check(timeouts[dev] < 3, "three GPU query timeouts")
                        nextcheck[dev] = time.monotonic()+15.
                        continue
                    timeouts[dev] = 0
                    if not evidence["ok"]:
                        nextcheck[dev] = time.monotonic()+45.
                        print(date(), "occupied", dev, evidence["other_processes"],
                              evidence["free_mib"], flush=True)
                        continue
                    while gpu and len(own) < per_card:
                        start(gpu.popleft(), dev, evidence)
                        own = {p.pid for p, (_, d) in busy.items() if d == dev}
            except Exception as exc:
                failures.append("dispatch failure: "+repr(exc))
                print(failures[-1], flush=True)
        if busy or cpu or gpu:
            time.sleep(.6 if busy else 5)
    lock.close()
    check(not failures, "; ".join(failures))
    check(finished == total == 252, "dispatch paused")
    check(len(results) == 36 and all(set(z) == set(UNITS) for z in results.values()),
          "coverage")
    return results
