"""离线虚拟进程与伪造回执。无 GPU、无训练、无正式样本或结果访问。"""
import copy
import subprocess
import sys
from unittest.mock import patch

from . import continue_fit as flow
from .coexist import SLOTS
from .common import allow_only, check, date, fetch, label, record
from .continue_fit import run_queue
from .dispatch import queues
from .gpu_guard import baseline
from .recording import location, sources
from .resource_pair import CheckedGuard, admission, combine, pmon
from .share_test import card, samples, resume


def measurements():
    a = samples(151)
    pre = {k: baseline(a, k, 600) for k in SLOTS}
    q = [{"ts": r["ts"], "cards": {k: dict(pids=[pre[k]["pid"]], values=[4], missing=[])
          for k in SLOTS}} for r in a[-40:]]
    data = dict(gpu=a, sm=q)
    check(all(admission(data, pre, 600).values()), "initial grants")
    for row in q[-3:]:
        row["cards"]["1"].update(values=[None], missing=["71"])
    check(admission(data, pre, 600)["1"] is None, "40 precheck")
    diff = copy.deepcopy(pre)
    diff["0"]["pid"] = "80"
    check(not any(admission(data, diff, 600).values()), "no new PID")
    row = pmon("#header\n0 70 C - -\n1 71 C+G 13 0\n")
    row2 = pmon("0 70 C 8 0\n")
    x = a[0]
    y = copy.deepcopy(x)
    y["cards"]["0"]["use"] = 38
    y["cards"]["0"]["free"] = 67000
    snap, sm = combine(y, row, row2, copy.deepcopy(x))
    check(sm == {"0": {"70": 8}, "1": {}} and snap["cards"]["0"]["free"] == 67000
          and snap["cards"]["0"]["use"] == 38, "conservative merge")
    snap, sm = combine(x, row, row, copy.deepcopy(x))
    check(sm == {"0": {"70": "-"}, "1": {"71": 13}}, "dash")
    c = snap["cards"]["0"]
    g = CheckedGuard(pre["0"])
    for i in range(3):
        check(g.capacity(4*i, c, {}, sm["0"])[0] == int(i == 2), "three readings")
    c["use"] = 99
    for i in range(3, 36):
        n, detail = g.capacity(4*i, c, {"99"}, sm["0"])
    check(n == 1 and not g.veto and detail["sm120"] is None and detail["valid"] == 0,
          "unknown SM with active worker")
    c["use"] = 8
    for j, val in enumerate((7, 8, 44, "-", 5, 6)):
        check(g.capacity(144+4*j, c, {}, {"70": val})[0] == int(j == 5), "reset at peak")
    check(g.capacity(180, c, {}, {"70": 1})[0] == 0, "time gap")
    for j in range(3):
        g.capacity(184+4*j, c, {}, {})
    check(g.veto, "missing rows")
    for val in (31, 61):
        g = CheckedGuard(pre["0"])
        for i in range(31):
            n, report = g.capacity(4*i, c, {"99"}, {"70": val if i % 2 else "-"})
        check(n == 0 and report["sm120"] == val and report["valid"] == 15
              and g.veto == (val == 61), "valid observations")
    g = CheckedGuard(pre["0"])
    c["early"]["87"] = 200
    check(g.capacity(1, c, {}, sm["0"])[0] == 0 and g.veto, "process turnover")


def prefix(out):
    cpu, gpu = queues()
    jobs = cpu+gpu[:1]
    pre = {"sets": {}}
    for t, b, alg in jobs:
        key = label(t, b)
        pre["sets"][key] = {}
        p = out/"fit"/key/alg
        p.mkdir(mode=0o700, parents=True)
        record(p/"exit.json", {"status": 0})
        record(p/"fit.json", {})
        record(p/"assignment.json", {})
        record(p/"done.json", {"tried": 176 if alg == "classic" else 13,
                               "gpu_name": "NVIDIA RTX 6000D"})
    h = flow.files(out, jobs)
    with patch.object(flow, "validate", lambda d, spec: fetch(d/"done.json")):
        classic, suffix = flow.verify_prefix(out, pre, h)
        check(len(classic) == 36 and suffix == gpu[1:], "resume position")
        (p/"fit.json").rename(p/"preserved.json")
        record(p/"fit.json", {"changed": True})
        try:
            flow.verify_prefix(out, pre, h)
        except ValueError as e:
            check("prefix digest" in str(e), "prefix failure")
        else:
            raise AssertionError("bad prefix accepted")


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
        if mode == "idle":
            cards["1"] = card(None)
        if mode == "both":
            cards = {d: card(None) for d in SLOTS}
            for pid, device in active.items():
                cards[device]["apps"][pid] = 1600
        if mode == "idle":
            for pid, device in active.items():
                cards[device]["apps"][pid] = 1600
        if mode == "missing" and started:
            sm = {"0": {}, "1": {}}
        if mode == "ok":
            for d in ("0", "1"):
                if d in active.values():
                    cards[d]["use"] = 99
                    sm[d] = {str(70+int(d)): "-"}
        for d in SLOTS:
            cards[d]["early"] = cards[d]["apps"].copy()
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
        check(job == jobs[len(started)] and (finished or not active or mode == "both"), "pilot or order")
        check(not proof["shared"] or proof["clean"] >= 3, "low samples")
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
        if mode in ("ok", "idle", "both"):
            raise
        reason = {"timeout": "monitor timeout", "pause": "pause", "missing": "first job resource check", "danger": "low free",
                  "failed": "child failure"}[mode]
        check(reason in str(e) and not active and len(started) == 1 and
              killed == ([1001] if mode == "danger" else []), "wrong failure")
        return
    check(mode in ("ok", "idle", "both") and not active and
          len(done) == len(finished) == len(started) == 215 and max(peaks) == 2 and
          sorted(r["index"] for r in done) == list(range(1, 216)), "scheduler exercise")
    if mode == "both":
        check(pilot == {"idle_only": True} and not any(r["shared"] for r in done), "idle")
    else:
        check(pilot["observed"] > 0 and pilot["job"] == jobs[0] and
              any(r["shared"] for r in done) and not all(r["shared"] for r in done), "mixed")
        if mode == "ok":
            check(pilot["dash"] == pilot["measures"] and pilot["numeric"] == 0, "unknown SM")

def main():
    s, d, rev = location()
    check(len(sys.argv) == 1, "fixed simulation")
    allow_only(d, s/"run1", [])
    out = s/"probes"/"sharetest2"
    out.mkdir(mode=0o700)
    start = date()
    measurements()
    prefix(out/"handoff")
    modes = ("ok", "idle", "both", "timeout", "missing", "danger", "failed", "pause")
    for mode in modes:
        exercise(queues()[1][1:], mode)
    resume(out/"final")
    meta = dict(code=rev, sources=sources(), start=start, end=date(), ok=True, formal_data=False,
                scenarios=modes, original=37, suffix=215, simulated_resume=252)
    print("receipt", record(out/"receipt.json", meta), flush=True)


if __name__ == "__main__":
    main()
