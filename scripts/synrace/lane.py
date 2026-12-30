"""仅允许重新核实同一原进程。无论多少次观察，都不批准其他进程。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import time

from .coexist import SLOTS
from .common import check, digest
from .gpu_guard import baseline, measure
from .resource_pair import CheckedGuard, combine, probe

ANCHOR = "9ee794619e73c0fb06ab33b56ef66c5c9915f1b3da6959df507dc8e0df17420a"
CAP = 3


def identity(pid):
    p = Path("/proc")/pid
    try:
        uid = p.stat().st_uid
        tick = (p/"stat").read_bytes().rsplit(b") ", 1)[1].split()[19].decode("ascii")
        return [pid, [uid, tick]]
    except (OSError, IndexError):
        return None


def anchors(s, old):
    path = s/"logs"/"gpuwindow4.log"
    with path.open("rb") as handle:
        header, raw = handle.readline(), handle.readline().rstrip(b"\n")
    check(header == b"Code checked: 49 files\n" and digest(raw) == ANCHOR, "origin evidence")
    base = json.loads(raw)["cards"]
    origin = {k: c["anchor"] for k, c in base.items()}
    boot = int(next(line for line in Path("/proc/stat").read_text().splitlines()
                    if line.startswith("btime ")).split()[1])
    check(set(origin) == set(SLOTS) and len({v[1][0] for v in origin.values()}) == 1, "account")
    for d, (pid, (uid, tick)) in origin.items():
        grant = old["grants"][d]
        check(pid == grant["pid"] and uid != os.getuid() and
              boot+int(tick)/os.sysconf("SC_CLK_TCK") < grant["start"], "process birth")
    return origin


def warm(s, latest_end, now):
    """只取上一训练单元结束以后的近段原始采样。过期时从空窗口开始。"""
    raw = (s/"logs"/"gpuwindow4.log").read_bytes()
    rows = [json.loads(b) for b in raw[:raw.rfind(b"\n")+1].splitlines()[1:]]
    ok = all("ts" in row and set(row.get("cards", ())) == set(SLOTS) and
             all({"use", "free", "apps", "anchor", "single"} <= set(c)
                 for c in row["cards"].values()) for row in rows)
    if not ok or not rows or not 0 <= now-rows[-1]["ts"] <= 8:
        return []
    return [r for r in rows if r["ts"] >= now-650 and r["ts"] > latest_end]


def observe(origin):
    early = measure()
    before = {d: identity(v[0]) for d, v in origin.items()}
    first = probe()
    time.sleep(.15)
    snap, sm = combine(early, first, probe(), measure())
    for d, c in snap["cards"].items():
        pid = origin[d][0]
        still = identity(pid)
        c["anchor"] = still if still and still == before[d] else None
        c["single"] = first[d].get(pid)
    return snap, sm


def permission(history, now, d, origin):
    # history 在任何名单、身份或内存条件不合格时清空，永远不含有我方任务的观测。
    if len(history) < 120 or history[-1][0]-history[0][0] < 600:
        return None, "waiting for full window"
    rows = [dict(ts=t, cards={d: c}) for t, c in history]
    grant = baseline(rows, d, now)
    if not grant or grant["pid"] != origin[0]:
        return None, "baseline not low"
    lost = worst = count = 0
    for _, c in history[-40:]:
        x = c["single"]
        if type(x) is int and 0 <= x <= 100:
            lost = 0
        else:
            count += 1
            lost += 1
            worst = max(lost, worst)
    if worst >= 3:
        return None, "three missing single readings"
    return dict(grant, precheck=40, missing=count, consecutive=worst), "qualified"


class Lane:
    def __init__(self, slot, origin, saved):
        self.slot = slot
        self.origin = origin
        self.cuts = saved["cuts"]
        self.retired = saved["retired"]
        self.window = []
        self.empty = 0
        self.guard = None
        self.sent = self.passed = False
        self.generation = 0
        self.last = None

    def persist(self):
        return dict(cuts=self.cuts, retired=self.retired)

    def revoke(self):
        if self.sent:
            self.cuts += 1
        self.guard = None
        self.window.clear()
        self.sent = self.passed = False

    def gap(self, now):
        self.window.clear()
        self.empty = 0
        if self.guard:
            self.guard.clean = 0
            self.guard.recover_until = now+120

    def take(self, trial):
        if self.guard:
            check(trial == (not self.passed), "trial mismatch")
            self.sent = True
            self.guard.clean = 0

    def sample(self, now, c, own, sm, *, warm_only=False):
        pid = self.origin[0]
        if self.last is not None and not 0 < now-self.last <= 8:
            self.gap(now)
        self.last = now
        left = set(c.get("early", c["apps"]))-set(own)
        right = set(c["apps"])-set(own)
        evidence = dict(shared=bool(left or right), other_processes=len(right),
                        free_mib=c["free"], use=c["use"], reason="ok", sm=None)

        def result(n, why):
            return n, dict(evidence, reason=why, cuts=self.cuts, retired=self.retired,
                           cycle=self.generation, warm=len(self.window))
        if warm_only and (left != {pid} or right != {pid} or c["anchor"] != self.origin):
            self.window.clear()
            return result(0, "unsuitable warm sample")
        if not left and not right:
            self.revoke()
            self.empty += 1
            if self.empty < 3:
                return result(0, "confirm empty")
            self.retired = True
            if c["free"] < (16000 if own else 64000) or (not own and c["use"] > 10):
                return result(0, "empty but busy")
            return result(2, "ok")
        self.empty = 0
        if c["anchor"] != self.origin:
            self.revoke()
            self.retired = True
            return result(0, "original process identity lost")
        if self.retired or self.cuts >= CAP:
            return result(0, "idle mode only")
        if left != {pid} or right != {pid} or c["free"] < 64000:
            self.revoke()
            return result(0, "other process or low memory")
        if self.guard is None:
            if own:
                self.window.clear()
                return result(0, "draining")
            self.window.append((now, c))
            self.window = [x for x in self.window if now-x[0] <= 645]
            if warm_only:
                return result(0, "historical sample")
            grant, why = permission(self.window, now, self.slot, self.origin)
            if grant is None:
                return result(0, why)
            self.guard = CheckedGuard(grant)
            self.generation += 1
            self.window.clear()
            fresh = grant
        else:
            fresh = None
        total, evidence = self.guard.capacity(now, c, own, sm)
        if fresh:
            evidence["baseline"] = fresh
        if self.guard.veto:
            self.revoke()
            return result(0, "external activity or monitoring loss")
        return result(total, evidence["reason"])
