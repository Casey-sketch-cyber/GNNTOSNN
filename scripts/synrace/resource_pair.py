"""只为原来的两个外部进程保留资格。两轮查询区分缺行、无值和有效读数。"""
from __future__ import annotations

import json
import statistics
import subprocess
import time

from .coexist import SLOTS
from .common import check
from .gpu_guard import Guard, baseline, history, measure, window


def pmon(text):
    rows = {d: {} for d in SLOTS}
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        slot, pid, kind, value, *_ = line.split()
        if kind not in ("C", "C+G"):
            continue
        check(slot in rows and pid.isdigit() and int(pid) > 0 and pid not in rows[slot],
              "pmon process")
        check(value == "-" or (value.isdigit() and 0 <= int(value) <= 100), "pmon SM")
        rows[slot][pid] = value if value == "-" else int(value)
    return rows


def probe():
    return pmon(subprocess.run(["nvidia-smi", "pmon", "-s", "u", "-c", "1"],
                check=True, text=True, capture_output=True, timeout=6).stdout)


def combine(first, a, b, last):
    """显存看低值、活动率看高值。无值和缺行不可互换。"""
    check(0 <= last["ts"]-first["ts"] <= 8, "slow observation")
    sm = {d: {} for d in SLOTS}
    for d in SLOTS:
        left, right = first["cards"][d], last["cards"][d]
        check(all(0 <= x["use"] <= 100 and x["free"] >= 0 for x in (left, right)), "GPU data")
        right["early"] = left["apps"]
        right["use"] = max(left["use"], right["use"])
        right["free"] = min(left["free"], right["free"])
        for pid in left["apps"].keys() & right["apps"].keys() & a[d].keys() & b[d].keys():
            sm[d][pid] = max((i for i in (a[d][pid], b[d][pid]) if i != "-"), default="-")
    return last, sm


def collect():
    first = measure()
    a = probe()
    time.sleep(.15)
    return combine(first, a, probe(), measure())


def load_window(folder):
    raw = (folder/"smverify2.log").read_bytes()
    lines = raw[:raw.rfind(b"\n")+1].splitlines()
    check(lines[0] == b"Code checked: 33 files", "monitor header")
    sm = [json.loads(s) for s in lines[1:][-40:]]
    return {"gpu": history(folder/"gpuwindow2.log"), "sm": sm}


def admission(data, initial, now):
    grants = {}
    for slot in SLOTS:
        g = baseline(data["gpu"], slot, now)
        grants[slot] = None
        if not g or not initial[slot] or g["pid"] != initial[slot]["pid"]:
            continue
        q = data["sm"]
        if (len(q) != 40 or q[0]["ts"] < g["start"] or not 0 <= now-q[-1]["ts"] < 9
                or not all(0 < y["ts"]-x["ts"] <= 8 for x, y in zip(q, q[1:]))):
            continue
        lost = worst = missing = 0
        for row in q:
            card = row["cards"][slot]
            if card["pids"] != [g["pid"]]:
                break
            if card["missing"] or not (len(card["values"]) == 1 and
                    type(card["values"][0]) is int and 0 <= card["values"][0] <= 100):
                missing += 1
                lost += 1
                worst = max(worst, lost)
            else:
                lost = 0
        else:
            if worst < 3:
                grants[slot] = dict(g, precheck=40, missing=missing, consecutive=worst)
    return grants


class CheckedGuard(Guard):
    """无我方进程且连续三次低载才能开始共用；无值不计作零。"""
    def __init__(self, grant):
        super().__init__(grant)
        self.clean = 0

    def gap(self):
        self.clean = 0
        self.recover_until = max(self.recover_until, time.time()+120)

    def capacity(self, now, card, own, sm):
        ext = sorted(set(card["apps"])-set(own))
        prev = sorted(set(card["early"])-set(own))
        report = dict(other_processes=len(ext), free_mib=card["free"], use=card["use"],
                      shared=bool(ext), sm=None, reason="ok")
        def hold(reason):
            report["reason"] = reason
            self.clean = 0
            return 0, report
        if prev != ext:
            self.veto = True
            return hold("process list changed")
        if not ext:
            self.clean = 0
            return super().capacity(now, card, own, sm)
        if not self.grant or self.absent or ext != [self.grant["pid"]]:
            self.veto = True
            return hold("unapproved external process")
        if card["free"] < 64000:
            self.veto = True
            return hold("low headroom")
        if self.first is None:
            self.first = now
        if self.last is not None and not 0 < now-self.last <= 8:
            self.recover_until = now+120
            self.clean = 0
        self.last = now
        value = sm.get(ext[0])
        if value is None:
            self.recover_until = now+120
            self.misses += 1
            if self.misses >= 3:
                self.veto = True
            return hold("missing process row")
        self.misses = 0
        check(value == "-" or (type(value) is int and 0 <= value <= 100), "SM reading")
        report["sm"] = value
        self.recent.append((now, value))
        self.recent = [z for z in self.recent if now-z[0] <= 135]
        active = window(self.recent, 120, now)
        if self.recover_until > now or (not active and now-self.first >= 120):
            return hold("stale window")
        if active:
            valid = [v for _, v in active if v != "-"]
            report.update(valid=len(valid), samples=len(active),
                          sm120=statistics.mean(valid) if valid else None)
            if valid and report["sm120"] > 60:
                self.veto = True
            if valid and report["sm120"] > 30:
                return hold("recent external activity")
        if self.veto:
            return hold("shared mode suspended")
        if own:
            self.clean = 0
            if len(own) > 1:
                return hold("drain")
            return 1, report
        if card["use"] > 30 or (value != "-" and value > 30):
            return hold("busy at launch")
        self.clean += 1
        report["clean"] = self.clean
        if self.clean < 3:
            report["reason"] = "confirm low activity"
            return 0, report
        return 1, report
