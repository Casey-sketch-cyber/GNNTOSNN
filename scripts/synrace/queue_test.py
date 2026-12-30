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
    calls = []
    def delta(t):
        ts[0] += t
    def hardware(dev, own):
        calls.append(dev)
        if len(calls) <= 2:
            raise subprocess.TimeoutExpired("synthetic", 20)
        return {"ok": True}
    class MockJob:
        def __init__(self, argv, env, stdout, **kw):
            nonlocal pause
            self.dest = Path(stdout.name).parent
            self.gpu = env["CUDA_VISIBLE_DEVICES"]
            self.pid = 500 + len(seen)
            self.key = tuple(argv[4:8])
            check(self.key not in seen, "duplicate job")
            seen.add(self.key)
            classes[self.gpu] += 1
            high[self.gpu] = max(high[self.gpu], classes[self.gpu])
            if pause and len(seen) >= 12:
                (work/"STOP").touch()
                pause = False
            self.target = fetch(self.dest/"assignment.json", argv[8])["target"]
            check((self.gpu == "") == (self.target[3] == "classic"), "mixed devices")
        def poll(self):
            classes[self.gpu] -= 1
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
        check(0 < len(seen) < 252 and sum(classes.values()) == 0, "drain")
        (work/"STOP").rename(work/"stopped-once")
        jobs = launch()
        check(len(seen) == 252 and high == {"": 4, "0": 2, "1": 2}, "coverage")
        blind = lambda: q.dispatch("blind", work, "test", ["0"], 1, fits=jobs, graphs=graphs)
        blind()
        check(len(seen) == 504, "blind coverage")
        expect(blind, "exist")
        seen.clear()
        work = base/"broken"
        work.mkdir()
        fail = True
        expect(launch, "worker failed")
        check(len(seen) == 8 and sum(classes.values()) == 0, "drain failure")
        expect(launch, "partial unit")
    return dict(fit_jobs=252, blind_jobs=252, timeout_recovery=True, pause_resume=True,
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
