"""隐藏 GPU，用虚拟进程覆盖资源准入、收尾以及旧调度器的再次接管。"""
import contextlib
import io
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

from . import dispatch as original
from .coexist import FIT, SLOTS, run_queue
from .common import GROUPS, allow_only, check, date, fetch, label, record
from .gpu_guard import Guard, baseline, classify
from .recording import location, sources


def card(pid, use=5, free=71000):
    return dict(use=use, free=free, apps={} if pid is None else {str(pid): 12000})


def samples(n, use=7, step=4):
    return [dict(ts=i*step, cards={"0": card(70, use), "1": card(71, use)}) for i in range(n)]


def rules():
    a = samples(151)
    g = baseline(a, "0", 600)
    check(g and g["samples"] == 151, "positive baseline")
    check(not baseline(a[:-1], "0", 596) and not baseline(samples(151, 31), "0", 600)
          and not baseline(a, "0", 612) and not baseline(samples(101, 5, 6), "0", 600),
          "window size, activity, stale")
    a[12]["cards"]["0"]["free"] = 63000
    check(baseline(a, "0", 600) is None, "baseline memory")
    a[12]["cards"]["0"] = card(71)
    check(baseline(a, "0", 600) is None, "different PID")
    q = Guard(g)
    sm = {"70": 9}
    check(q.capacity(1, card(70), {}, sm)[0] == 1, "one shared")
    check(q.capacity(2, card(70, 99), {}, sm)[0] == 0, "instant activity")
    check(q.capacity(3, card(None), {}, {})[0] == 2, "free card")
    check(q.capacity(4, card(70), {}, sm)[0] == 0, "no unverified restart")
    double = card(70)
    double["apps"]["88"] = 5
    for c in (double, card(80), card(70, free=63000)):
        u = Guard(g)
        check(u.capacity(1, c, {}, sm)[0] == 0 and u.veto, "foreign change")
    q = Guard(g)
    for j in range(31):
        n, _ = q.capacity(4*j, card(70), {}, {"70": 61})
    check(n == 0 and q.veto, "persistent load")
    q = Guard(g)
    for j in range(31):
        check(q.capacity(j*4, card(70), {}, sm)[0] == 1, "complete low activity")
    check(q.capacity(130, card(70), {}, sm)[1]["reason"] == "stale window", "gap admitted")
    for j in range(1, 30):
        check(q.capacity(130+j*4, card(70), {}, sm)[0] == 0, "premature admission")
    check(q.capacity(250, card(70), {}, sm)[0] == 1, "window did not recover")
    q = Guard(g)
    for j in range(3):
        n, _ = q.capacity(4*j, card(70), {}, {})
    check(n == 0 and q.veto, "missing metrics")
    check(classify(card(100, free=15999), {"100"}) == "emergency"
          and classify(card(100), {"100"}) == "oversize", "pressure")


def exercise(jobs, mode):
    grants = {d: baseline(samples(151), d, 600) for d in SLOTS}
    now = [603.]
    started, active, finished, killed, peaks = [], {}, [], [], []
    def advance(seconds):
        now[0] += seconds+1
    def observe():
        if mode == "timeout" and started:
            raise subprocess.TimeoutExpired("mock", 2)
        cards = {d: card(70+int(d)) for d in SLOTS}
        if mode == "ok" and len(started) >= 10:
            cards["1"] = card(None)
        sm = {"0": {"70": 3}, "1": {"71": 7}}
        for pid, device in active.items():
            cards[device]["apps"][pid] = 1600
            if mode == "danger":
                cards[device]["free"] = 10000
        return dict(cards=cards, ts=now[0]), sm
    class P:
        def __init__(self, index, dev):
            self.pid = 1000+index
            self.done_at = now[0]+15
            self.rc = int(mode == "failed")
            active[str(self.pid)] = dev
        def poll(self):
            if now[0] < self.done_at:
                return None
            active.pop(str(self.pid), None)
            return self.rc
        def terminate(self):
            killed.append(self.pid)
            self.rc = -15
            self.done_at = now[0]
    def launch(job, dev, proof):
        check(job == jobs[len(started)] and (finished or not active), "pilot or order")
        started.append(job)
        proc = P(len(started), dev)
        amt = list(active.values()).count(dev)
        peaks.append(amt)
        check(amt <= (1 if proof["shared"] else 2), "capacity")
        return proc
    def verify(job, dev, rc):
        check(rc == 0, "child failure")
        finished.append(job)
        return "abc"
    try:
        pilot, done = run_queue(jobs, grants, launch, verify, observe, lambda x: None,
                                lambda: mode == "pause" and bool(active), advance)
    except ValueError as e:
        if mode == "ok":
            raise
        reason = {"timeout": "monitor timeout", "pause": "pause", "danger": "low free",
                  "failed": "child failure"}[mode]
        check(reason in str(e) and not active and len(started) == 1 and
              killed == ([1001] if mode == "danger" else []), "wrong failure")
        return
    check(mode == "ok" and pilot["observed"] >= 1 and not active and
          len(done) == len(finished) == len(started) == 216 and max(peaks) == 2,
          "scheduler exercise")

def resume(out):
    # 创建占位项，原调度程序只能走复核，不允许再派发。
    folder = out/"fit"
    batch = {label(t, b): {} for t, b in GROUPS}
    cases = sum(original.queues(), [])
    for t, b, alg in cases:
        p = folder/label(t, b)/alg
        p.mkdir(mode=0o700, parents=True)
        dev = "" if alg == "classic" else "0"
        record(p/"assignment.json", original.target("fit", t, b, alg, FIT, dev, {}))
        record(p/"done.json", {"seconds": 1})
    def verify(p, expected):
        check(fetch(p/"assignment.json") == expected, "version")
        return fetch(p/"done.json")
    with patch.object(original, "validate", verify), patch.object(original.subprocess, "Popen",
            side_effect=AssertionError("relaunched")), contextlib.redirect_stdout(io.StringIO()):
        jobs = original.dispatch("fit", out, FIT, list(SLOTS), 2, sets=batch)
        check(sum(len(row) for row in jobs.values()) == 252, "resume")
        (p/"done.json").rename(p/"unavailable.json")
        try:
            original.dispatch("fit", out, FIT, list(SLOTS), 2, sets=batch)
        except ValueError as e:
            check("partial unit" in str(e), "incomplete refusal")
        else:
            raise AssertionError("partial accepted")


def main():
    s, d, rev = location()
    check(len(sys.argv) == 1, "fixed test")
    allow_only(d, s/"run1", [])
    out = s/"probes"/"sharetest1"
    out.mkdir(mode=0o700)
    start = date()
    rules()
    _, jobs = original.queues()
    for mode in ("ok", "timeout", "danger", "failed", "pause"):
        exercise(jobs, mode)
    resume(out)
    result = dict(ok=True, code=rev, sources=sources(), start=start, end=date(),
                  jobs=216, simulated_resume=252, formal_data=False)
    print("receipt", record(out/"receipt.json", result), flush=True)


if __name__ == "__main__":
    main()
