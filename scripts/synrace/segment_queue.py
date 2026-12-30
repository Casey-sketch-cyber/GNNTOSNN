"""续接等待、逐卡再准入和退让。只持有并控制本调度器直接创建的进程。"""
from __future__ import annotations

from datetime import datetime, timezone
import subprocess
import time

from .coexist import SLOTS
from .common import check
from .gpu_guard import classify

END = datetime(2026, 12, 31, 1, 0, tzinfo=timezone.utc).timestamp()
IDLE = 7200


def loop(jobs, first, lanes, sample, launch, verify, log, paused,
         clock=time.time, wait=time.sleep):
    index = first
    current, finished, errors = {}, [], []
    blocked = None
    stopping = None
    timeout = 0
    while current or index < len(jobs):
        now = clock()
        limits = {}
        exited = False
        try:
            if paused():
                stopping = "pause"
            if now >= END:
                stopping = "deadline"
        except Exception as e:
            errors.append(repr(e))
        try:
            snap, usage = sample()
            now = snap["ts"]
            timeout = 0
            for d in SLOTS:
                c, lane = snap["cards"][d], lanes[d]
                own = {str(p.pid): p for p, row in current.items() if row["card"] == d}
                status = classify(c, own)
                if status == "emergency":
                    for p in own.values():
                        if p.poll() is None:
                            p.terminate()
                    errors.append("emergency stopped own workers")
                elif status == "oversize" or any(c["early"].get(p, 0) > 8192 for p in own):
                    errors.append("own peak exceeds limit")
                for pid, p in own.items():
                    row = current[p]
                    row["min_free"] = min(row["min_free"], c["free"])
                    value = usage[d].get(lane.origin[0]) if row["shared"] else None
                    row["measures"] += 1
                    row["numeric"] += int(type(value) is int)
                    row["dash"] += int(value == "-")
                    if pid in c["early"] or pid in c["apps"]:
                        row["observed"] += 1
                        row["max_mib"] = max(row["max_mib"], c["early"].get(pid, 0),
                                             c["apps"].get(pid, 0))
                n, proof = lane.sample(now, c, own, usage[d])
                limits[d] = (max(n-len(own), 0), proof)
            own_ids = {d: [str(p.pid) for p, r in current.items() if r["card"] == d]
                       for d in SLOTS}
            log(dict(ts=now, capacity=limits, cards=snap["cards"], sm=usage, owners=own_ids))
        except subprocess.TimeoutExpired:
            limits.clear()
            timeout += 1
            when = clock()
            for lane in lanes.values():
                lane.gap(when)
            log(dict(at=when, query_timeout=timeout))
            if timeout >= 3:
                errors.append("three monitor timeouts")
        except Exception as e:
            limits.clear()
            errors.append(repr(e))

        for p, row in list(current.items()):
            code = p.poll()
            if code is None:
                continue
            del current[p]
            exited = True
            try:
                lane = lanes[row["card"]]
                row["done"] = verify(row["job"], row["card"], code)
                check(code == 0, "worker failure")
                if row["trial"]:
                    intact = lane.guard is not None and lane.generation == row["cycle"]
                    if intact:
                        check(row["observed"] > 0 and 0 < row["max_mib"] <= 8192 and
                              row["min_free"] >= 64000, "unverified trial resources")
                        lane.passed = True
                    row["resource_pass"] = intact
                finished.append(row)
                log(dict(at=clock(), end=row["index"], completed=len(finished), result=row))
            except Exception as e:
                errors.append(repr(e))
        if current or exited:
            blocked = None
        if not current and blocked is not None and now-blocked >= IDLE and not stopping:
            stopping = "idle"
        if not current and (errors or stopping or index == len(jobs)):
            break
        if not errors and not stopping and not exited and limits and not any(
                item["trial"] for item in current.values()):
            # 新一轮试用先行，试用已在途时另一张卡不能新增任务。
            def priority(d):
                proof = limits[d][1]
                return (not (proof["shared"] and not lanes[d].passed), proof["shared"], d)
            try:
                for d in sorted(SLOTS, key=priority):
                    if any(item["trial"] for item in current.values()):
                        break
                    available, proof = limits[d]
                    lane = lanes[d]
                    for _ in range(min(available, len(jobs)-index)):
                        if paused() or clock() >= END:
                            stopping = "deadline" if clock() >= END else "pause"
                            break
                        trial = proof["shared"] and not lane.passed
                        evidence = dict(proof, index=d, scheduler="renewable", pilot=trial, at=now)
                        lane.take(trial)
                        p = launch(jobs[index], d, evidence)
                        current[p] = dict(index=index, card=d, cycle=lane.generation, job=jobs[index],
                                          shared=proof["shared"], trial=trial, measures=0, numeric=0,
                                          dash=0, min_free=proof["free_mib"], observed=0, max_mib=0)
                        log(dict(at=clock(), start=index, job=jobs[index], gpu=d,
                                 trial=trial, shared=proof["shared"], cycle=lane.generation))
                        index += 1
                        if trial:
                            break
                    if stopping:
                        break
            except Exception as e:
                errors.append(repr(e))
        if not current:
            if errors or stopping:
                break
            if blocked is None:
                blocked = now
            if now-blocked >= IDLE:
                stopping = "idle"
                break
        else:
            blocked = None
        if errors:
            log(dict(at=clock(), failure=errors[:3]))
        if current or index < len(jobs):
            wait(2.5)
    check(not errors, " | ".join(errors[:3]))
    check(not current and sorted(v["index"] for v in finished) == list(range(first, index)),
          "incomplete run")
    check(index == len(jobs) or stopping in ("idle", "deadline", "pause"), "stopping cause")
    return ("complete" if index == len(jobs) and not stopping else stopping), finished
