"""原服务器纯模拟：多轮准入、单卡接续、三段校验、超时与紧急制动。"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from unittest.mock import patch

from . import ledger
from .coexist import FIT, SLOTS
from .common import allow_only, check, date, digest, encode, fetch, label, record
from .dispatch import queues
from .lane import Lane, warm
from .ledger import INITIAL, events, inventory_rows, manifest_head, next_head
from .recording import location, sources
from .segment_queue import END, IDLE, loop
from .segments import TEST_DIR
from .share_test import resume

ORIG = {d: [str(70+int(d)), [198, "9001"]] for d in SLOTS}


def sample(d="0", load=4, single=4):
    pid, _ = ORIG[d]
    return dict(use=load, free=72100, apps={pid: 12000}, early={pid: 12000},
                single=single, anchor=ORIG[d])


def ready(d):
    lane = Lane(d, ORIG[d], INITIAL[d])
    for i in range(151):
        lane.sample(i*4, sample(d), {}, {}, warm_only=True)
    return lane


def rules():
    l = ready("0")
    c = sample()
    m = {"70": 4}
    for i in range(3):
        check(l.sample(604+4*i, c, {}, m)[0] == int(i == 2), "three readings")
    l.gap(616)
    for i in range(32):
        check(l.sample(616+i*4, c, {}, m)[0] == 0, "observation gap")
    check(l.sample(744, c, {}, m)[0] == 1, "gap recovered")
    l.take(True)
    diff = sample()
    diff["anchor"] = ["70", [198, "9002"]]
    check(l.sample(748, diff, {}, m)[0] == 0 and l.retired and l.cuts == 1, "PID reuse")
    check(l.sample(752, c, {}, m)[0] == 0, "retired")
    l = ready("0")
    for i in range(3):
        l.sample(604+4*i, sample(single="-"), {}, {}, warm_only=True)
    n, r = l.sample(616, sample(single="-"), {}, m)
    check(not n and not l.guard and "missing single" in r["reason"], "strict first pmon")
    c = sample()
    c["free"] = 63999
    l.sample(620, c, {}, m)
    check(not l.window and not l.cuts, "memory reset before launch")
    l = ready("0")
    c = sample()
    c["free"] = 64000
    for i in range(3):
        l.sample(604+4*i, c, {}, m)
    l.take(True)
    for i in range(3):
        l.sample(616+4*i, c, {"88"}, {})
    check(l.cuts == 1 and l.guard is None, "missing rows")
    l = ready("0")
    for i in range(3):
        c = sample()
        c["early"] = c["apps"] = {}
        check(l.sample(604+4*i, c, {}, {})[0] == (2 if i == 2 else 0), "empty gate")
    check(l.retired, "empty then shared")
    for val in (31, 61):
        l = ready("0")
        for i in range(3):
            l.sample(604+4*i, sample(), {}, m)
        l.take(True)
        for i in range(40):
            l.sample(616+4*i, sample(), {"88"}, {"70": val})
        check(l.cuts == (val > 60), "rolling threshold")


def example(mode):
    now = [END if mode == "deadline" else 604.]
    lanes = {d: ready(d) for d in SLOTS}
    if mode not in ("two", "free"):
        lanes["1"].retired = True
        lanes["1"].window.clear()
    n = 3
    shift = END-12-604 if mode == "last" else 0
    if shift:
        now[0] += shift
        for lane in lanes.values():
            lane.last += shift
            lane.window = [(z+shift, c) for z, c in lane.window]
    jobs = queues()[1][:n+(1 if shift else 9)]
    by_pid, sent, stopped, output = {}, [], [], []
    def clock():
        return now[0]
    def wait(t):
        now[0] += 4
    def poll():
        if mode == "timeout" and sent:
            raise subprocess.TimeoutExpired("pmon", 6)
        cards = {d: sample(d) for d in SLOTS}
        if mode == "free":
            for c in cards.values():
                c["apps"] = {}
        for pid, p in by_pid.items():
            c = cards[p.d]
            c["apps"][pid] = 1100
            if mode == "cut" or mode == "one" and len(sent) == 1:
                c["apps"]["88"] = 1200
            if mode == "danger":
                c["free"] = 15999
            if mode == "over":
                c["apps"][pid] = 8193
        for c in cards.values():
            c["early"] = dict(c["apps"])
        return dict(ts=clock(), cards=cards), {"0": {"70": 5}, "1": {"71": 5}}
    class Proc:
        def __init__(self, d, trial):
            self.pid = 1200+len(sent)
            self.d, self.trial = d, trial
            self.exit = clock()+16
            self.rc = 1 if mode == "fail" else 0
            by_pid[str(self.pid)] = self
        def poll(self):
            if clock() < self.exit:
                return None
            by_pid.pop(str(self.pid), None)
            return self.rc
        def terminate(self):
            stopped.append(self.pid)
            self.exit = clock()
            self.rc = -15
    def launch(job, d, evidence):
        check(job == jobs[n+len(sent)] and not any(p.trial for p in by_pid.values()), "order")
        check(sum(p.d == d for p in by_pid.values()) < (1 if evidence["shared"] else 2), "slots")
        sent.append((clock(), d, evidence))
        return Proc(d, evidence["pilot"])
    def validate(job, d, code):
        check(code == 0, "bad worker")
        return "simulated"
    def paused():
        return mode == "pause" and bool(sent)
    try:
        why, result = loop(jobs, n, lanes, poll, launch, validate, output.append, paused, clock, wait)
    except ValueError as e:
        expected = {"danger": "emergency", "over": "exceeds", "fail": "bad worker",
                    "timeout": "three monitor timeouts"}
        check(mode in expected and expected[mode] in str(e) and not by_pid and
              stopped == ([1201] if mode == "danger" else []), "wrong failure")
        return
    check(not by_pid and len(result) == len(sent), "unclosed")
    initial = copy.deepcopy(INITIAL)
    initial["1"]["retired"] = mode not in ("two", "free")
    pre = [dict(ts=i*4+shift, cards={d: sample(d) for d in SLOTS}) for i in range(151)]
    # 将元组转成数组，与真实日志的 JSON 往返一致。
    log = json.loads(encode(output))
    expected = {k: l.persist() for k, l in lanes.items()}
    check(ledger.replay(ORIG, initial, pre, -1, log) == expected, "replay")
    log[0]["capacity"]["0"][0] += 1
    reject(lambda: ledger.replay(ORIG, initial, pre, -1, log), "resource replay")
    if mode == "last":
        check(why == "complete" and len(sent) == 1 and sent[0][0] < END < clock(),
              "last job past deadline")
    elif mode == "cut":
        check(why == "idle" and len(sent) == 3 and lanes["0"].cuts == 3 and
              all(v["trial"] and not v["resource_pass"] for v in result)
              and clock()-sent[-1][0] >= IDLE, "cut limit")
    elif mode in ("deadline", "pause"):
        check(why == mode and len(sent) == int(mode == "pause"), "stop")
    else:
        check(why == "complete" and len(result) == 9, "complete")
        if mode == "one":
            check(not result[0]["resource_pass"] and result[1]["resource_pass"] and
                  sent[1][0]-sent[0][0] > 600 and lanes["0"].cuts == 1, "fresh admission")
        elif mode == "two":
            check(sum(v["trial"] for v in result) == 2 and {v["card"] for v in result}
                  == set(SLOTS), "two trials")
        elif mode == "free":
            check(not any(v["shared"] for v in result), "empty only")
        else:
            raise AssertionError("missing rejection")


def reject(call, why):
    try:
        call()
    except ValueError as e:
        check(why in str(e), "unexpected rejection")
    else:
        raise AssertionError(why)


def fixtures(out):
    logs = out/"logs"
    logs.mkdir()
    line = dict(ts=900, cards={d: sample(d) for d in SLOTS})
    (logs/"gpuwindow4.log").write_bytes(b"mock\n"+encode(line)+b'{"incomplete":{}')
    check(warm(out, 899, 902) == [line] and not warm(out, 900, 902)
          and not warm(out, 899, 909), "partial line, boundary, stale window")
    del line["cards"]["0"]["single"]
    (logs/"gpuwindow4.log").write_bytes(b"mock\n"+encode(line))
    check(not warm(out, 899, 902), "missing simultaneous activity")
    work = out/"ledger"
    cpu, gpu = queues()
    pre = dict(sets={})
    for t, b, alg in cpu+gpu[:5]:
        tag = label(t, b)
        pre["sets"][tag] = {}
        folder = work/"fit"/tag/alg
        folder.mkdir(mode=0o700, parents=True)
        dev = "" if alg == "classic" else "1"
        record(folder/"assignment.json", dict(device=dev))
        record(folder/"done.json", dict(tried=13 if dev else 176, gpu_name="NVIDIA RTX 6000D"))
        record(folder/"fit.json", {})
        record(folder/"exit.json", dict(status=0, end=date()))
        if dev:
            idx = gpu.index((t, b, alg))
            record(folder/"resources.json", dict(shared=True, other_processes=1,
                   index=dev, scheduler="shared-resume" if idx < 3 else "renewable",
                   training_version=FIT, pilot=True, clean=3, use=5, sm=5, free_mib=69010,
                   cycle=idx))
    with patch.object(ledger, "validate", lambda p, spec: fetch(p/"done.json")):
        rows = inventory_rows(work, pre)
        (folder/"exit.json").rename(folder/"missing")
        reject(lambda: inventory_rows(work, pre), "partial unit")
        (folder/"missing").rename(folder/"exit.json")
        p = work/"fit"/"R-8"/"sage"
        p.rename(p.parent/"other")
        reject(lambda: inventory_rows(work, pre), "discontinuous")
        (p.parent/"other").rename(p)
    state = copy.deepcopy(INITIAL)
    head = manifest_head(rows, [{"end": 3, "stop": "previous"}], state)
    # 模拟旧段的两次派发、验收和超时退场。
    old = [dict(ts=0, capacity={})]
    for n in (1, 2):
        old.extend([dict(start=n, job=rows[n+36]["job"], gpu="1", shared=True),
                    dict(end=n, completed=n, trial=True)])
    old.append(dict(draining=["blocked for 30 minutes"]))
    (work/"monitor.jsonl").write_bytes(b"".join(encode(r) for r in old))
    check(events(work, work, rows[36:], 1, legacy=True)[0] == 2, "old stage")
    for j in (3, 4):
        start = {"from": j, "states": state, "previous": digest(encode(head))}
        row = rows[j+36]
        entry = dict(index=j, job=row["job"], card="1", trial=True, resource_pass=True,
                     done=row["hashes"]["done.json"], cycle=j, shared=True,
                     observed=3, max_mib=1024, min_free=68900)
        history = [dict(ts=1, capacity={}), dict(start=j, job=row["job"], gpu="1", shared=True,
                   trial=True, cycle=j), dict(end=j, completed=1, result=entry)]
        path = work/f"step{j}"
        path.mkdir()
        (path/"monitor.jsonl").write_bytes(b"".join(encode(x) for x in history))
        check(events(work, path, rows[36:], j) == (1, [entry]), "new stage")
        start.update(code="mock")
        end = {"from": j, "next_index": j+1, "states": state, "reason": "idle"}
        reject(lambda: next_head(rows, head, dict(start, previous="wrong"), end, {}), "chain")
        reject(lambda: next_head(rows, head, start, dict(end, reason="emergency"), {}), "stop reason")
        head = next_head(rows, head, start, end, {"entry": j})
    check(len(head["segments"]) == 3 and len(head["rows"]) == 41, "three stages")


def main():
    s, d, rev = location()
    check(len(sys.argv) == 1, "fixed simulation")
    allow_only(d, s/"run1", [])
    out = s/"probes"/TEST_DIR
    out.mkdir(mode=0o700)
    doc = dict(code=rev, sources=sources(), formal_data=False, start=date())
    rules()
    cases = ("two", "free", "one", "cut", "pause", "fail", "deadline", "last", "over", "danger",
             "timeout")
    for mode in cases:
        example(mode)
    fixtures(out)
    resume(out/"old")
    doc.update(ok=True, scenarios=cases, steps=3, legacy_resume=252, end=date())
    print("receipt", record(out/"receipt.json", doc), flush=True)


if __name__ == "__main__":
    main()
