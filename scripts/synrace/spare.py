"""新进程须独立通过十分钟确认，原资格永不恢复。"""
from __future__ import annotations

import time

from .coexist import SLOTS
from .common import check
from .gpu_guard import measure, window
from .lane import CAP, Lane, identity, permission
from .resource_pair import CheckedGuard, combine, probe


def observe(lanes):
    """待观察卡只核对唯一进程，已获资格的卡固定核对该身份。"""
    early = measure()
    before = {}
    for d, lane in lanes.items():
        apps = early["cards"][d]["apps"]
        pid = lane.origin[0] if lane.guard else next(iter(apps)) if len(apps) == 1 else None
        before[d] = identity(pid) if pid else None
    first = probe()
    time.sleep(.15)
    snap, values = combine(early, first, probe(), measure())
    for d, c in snap["cards"].items():
        a = before[d]
        if a and a[1][0] == lanes[d].uid and a == identity(a[0]):
            c.update(anchor=a, single=first[d].get(a[0]))
        else:
            c.update(anchor=None, single=None)
    return snap, values


def quiet(chunk):
    n = len(chunk)
    return (n > 0 and sum(z[1]["use"] for z in chunk) <= 20*n
            and sum(z[1]["use"] >= 90 for z in chunk)*10 <= n)


def examine(entries, now, slot, candidate):
    admit, reason = permission(entries, now, slot, candidate)
    if not admit:
        return None, reason
    recent = window(entries, 120, now)
    if not quiet(window(entries, 600, now)) or not quiet(recent):
        return None, "high mean or peak fraction"
    return admit, "qualified"


class Spare(Lane):
    """旧的 retired 字段只读，used 单独标明新身份额度。"""

    def __init__(self, slot, originals, saved):
        super().__init__(slot, originals[slot], saved)
        check(self.retired is True and 0 <= self.cuts <= CAP, "original not retired")
        self.previous = list(originals.values())
        self.uid = self.origin[1][0]
        self.used = saved.get("used", False)
        check(type(self.used) is bool and all(a[1][0] == self.uid for a in self.previous),
              "account history")

    def persist(self):
        return dict(super().persist(), used=self.used)

    def sample(self, now, c, own, sm):
        if self.last is not None and not 0 < now-self.last <= 8:
            self.gap(now)
        self.last = now
        left = set(c["early"])-set(own)
        right = set(c["apps"])-set(own)
        info = dict(shared=bool(left or right), other_processes=len(right),
                    free_mib=c["free"], use=c["use"], reason="ok", sm=None)

        def result(n, why):
            return n, dict(info, reason=why, cuts=self.cuts, retired=self.retired,
                           cycle=self.generation, warm=len(self.window), used=self.used)

        if not left and not right:
            self.revoke()
            self.empty += 1
            if self.empty < 3:
                return result(0, "confirm empty")
            if c["free"] < (16000 if own else 64000) or (not own and c["use"] > 10):
                return result(0, "empty but busy")
            return result(2, "ok")

        self.empty = 0
        a = c["anchor"]
        if (not a or a[1][0] != self.uid or a in self.previous or left != {a[0]} or
                right != left or c["free"] < 64000 or self.guard and a != self.origin):
            self.revoke()
            return result(0, "not a single eligible process")
        fresh = None
        if self.guard is None:
            if self.used or self.cuts >= CAP or own:
                self.window.clear()
                return result(0, "waiting for empty card")
            if a != self.origin:
                self.window.clear()
                self.origin = a
            self.window.append((now, c))
            self.window = [r for r in self.window if now-r[0] <= 645]
            fresh, why = examine(self.window, now, self.slot, a)
            if fresh is None:
                return result(0, why)
            self.used = True
            self.guard = CheckedGuard(fresh)
            self.generation += 1
            self.window.clear()
        total, info = self.guard.capacity(now, c, own, sm)
        if fresh:
            info["baseline"] = fresh
        if self.guard.veto:
            self.revoke()
            return result(0, "external activity or monitoring loss")
        return result(total, info["reason"])


def build(originals, states):
    return {k: Spare(k, originals, states[k]) for k in SLOTS}
