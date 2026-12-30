"""新私有目录上的调度演练。图数据、CUDA、正式工作区均不接入。"""
from __future__ import annotations

import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from . import dispatch as q
from .common import (GROUPS, SPLITS, TASKS, UNITS, allow_only, check, date, fetch, label,
                     record)
from .recording import location, sources


def verify(path, spec):
    check(fetch(path/"assignment.json") == spec, "misrouted assignment")
    got = fetch(path/"done.json")
    check(got["target"] == spec["target"], "simulated assignment")
    return got


def exercise(base):
    work = base/"normal"
    work.mkdir()
    seen = set()
    fail = False
    pause = True
    classes = {"": 0, "0": 0, "1": 0}
    high = classes.copy()
    ts = [0.]
    mode = "recovery"
    calls = {"0": [], "1": []}
    retry = set()
    active_read = set()
    outage = []
    gpu_finished = 0
    cpu_first = False
    def delta(t):
        ts[0] += t
    def hardware(dev, own):
        nonlocal cpu_first
        if mode == "outage" and dev == "0":
            outage.append(ts[0])
            raise subprocess.TimeoutExpired("outage", 20)
        if mode == "recovery":
            history = calls[dev]
            history.append(ts[0])
            if len(history) == 1:
                cpu_first = high == {"": 4, "0": 0, "1": 0}
                return {"ok": False, "other_processes": 1, "free_mib": 72000}
            if len(history) <= 3:
                raise subprocess.TimeoutExpired("synthetic", 20)
            if len(history) == 4:
                check(history[1] >= history[0] + 45 and history[2] >= history[1] + 15
                      and history[3] >= history[2] + 15, "early GPU retry")
                retry.add(dev)
            if own:
                check(len(own) == classes[dev] == 1, "worker count")
                active_read.add(dev)
        return {"ok": True}
    class MockJob:
        def __init__(self, argv, env, stdout, **kw):
            self.dest = Path(stdout.name).parent
            self.gpu = env["CUDA_VISIBLE_DEVICES"]
            self.pid = 500 + len(seen)
            self.key = tuple(argv[4:8])
            check(self.key not in seen, "duplicate job")
            seen.add(self.key)
            classes[self.gpu] += 1
            high[self.gpu] = max(high[self.gpu], classes[self.gpu])
            self.delay = 0
            if self.gpu and classes[self.gpu] == 1:
                self.delay = 65 if mode == "outage" else 2
            self.target = fetch(self.dest/"assignment.json", argv[8])["target"]
            check((self.gpu == "") == (self.target[3] == "classic"), "mixed devices")
        def poll(self):
            nonlocal pause, gpu_finished
            if self.delay:
                self.delay -= 1
                return None
            classes[self.gpu] -= 1
            if self.gpu:
                gpu_finished += 1
            if pause and gpu_finished >= 4 and len(active_read) == 2:
                (work/"STOP").touch()
                pause = False
            if fail:
                return 23
            record(self.dest/"done.json", {"target": self.target, "seconds": 1, "sha": "mock"})
            return 0
    def expect(fn, msg):
        try:
            fn()
        except (ValueError, FileExistsError) as e:
            check(msg in str(e), "wrong refusal")
            return
        raise AssertionError("expected refusal")
    sets = {label(t, b): {} for t, b in GROUPS}
    graphs = {t: {s: "mock" for s in SPLITS} for t in TASKS}
    with patch.object(q, "resources", hardware), patch.object(q, "validate", verify), \
         patch.object(q.subprocess, "Popen", MockJob), patch.object(q.time, "sleep", delta), \
         patch.object(q.time, "monotonic", lambda: ts[0]), contextlib.redirect_stdout(io.StringIO()):
        launch = lambda: q.dispatch("fit", work, "test", ["0", "1"], 2, sets=sets)
        expect(launch, "paused")
        recovered = retry == active_read == {"0", "1"}
        drained = 0 < len(seen) < 252 and sum(classes.values()) == 0 and gpu_finished >= 4
        check(cpu_first and recovered and drained, "recovery before STOP")
        (work/"STOP").rename(work/"stopped-once")
        mode = "other"
        jobs = launch()
        check(len(seen) == 252 and high == {"": 4, "0": 2, "1": 2}, "coverage")
        blind = lambda: q.dispatch("blind", work, "test", ["0"], 1, fits=jobs, graphs=graphs)
        blind()
        check(len(seen) == 504, "blind coverage")
        expect(blind, "exist")
        seen.clear()
        work = base/"outage"
        work.mkdir()
        mode = "outage"
        expect(launch, "three GPU query timeouts")
        refused = (len(outage) == 3 and outage[1] >= outage[0]+15 and outage[2] >= outage[1]+15
                   and 36 < len(seen) < 252 and not any(classes.values()))
        check(refused, "timeout did not drain")
        seen.clear()
        mode = "other"
        work = base/"broken"
        work.mkdir()
        fail = True
        expect(launch, "worker failed")
        check(len(seen) == 8 and sum(classes.values()) == 0, "drain failure")
        expect(launch, "partial unit")
    return dict(fit_jobs=252, blind_jobs=252, timeout_recovery=recovered, pause_resume=drained,
                busy_cpu_only=cpu_first, third_timeout_stops=refused,
                overlap_rejected=True, partial_failed=True, peak=high)


def main():
    s, _, rev = location()
    tag = sys.argv[1]
    check(tag.isalnum(), "tag")
    out = s/"probes"/tag
    out.mkdir(mode=0o700)
    start = date()
    evidence = exercise(out)
    raw = out/"forbidden"
    raw.mkdir()
    (raw/"file").touch()
    allow_only(raw, out/"normal", [])
    try:
        (raw/"file").read_bytes()
    except PermissionError:
        pass
    else:
        raise AssertionError("blocked corpus root")
    data = dict(success=True, mode="scheduler", checks=evidence, raw_denied=True,
                formal_data=False, start=start, finished=date(), code=rev, sources=sources())
    print(record(out/"receipt.json", data), flush=True)


if __name__ == "__main__":
    main()
