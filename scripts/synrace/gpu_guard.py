"""只对服务器 GPU 资源采样，不接触任务文件，原始进程号仅保留在私有日志。"""
import json
import statistics
import subprocess as sp
import time

from .common import check


def q(key):
    result = sp.run(["nvidia-smi", "--query-"+key, "--format=csv,noheader,nounits"],
                    check=True, text=True, capture_output=True, timeout=10)
    return [[c.strip() for c in r.split(",")] for r in result.stdout.splitlines() if r.strip()]


def measure():
    info = q("gpu=index,uuid,name,utilization.gpu,memory.free")
    slots = {}
    cards = {}
    for ix, uid, name, use, free in info:
        if ix not in ("0", "1") or name != "NVIDIA RTX 6000D" or ix in cards:
            raise ValueError("gpu")
        slots[uid] = ix
        cards[ix] = dict(use=int(use), free=int(free), apps={})
    if set(cards) != {"0", "1"}:
        raise ValueError("missing card")
    for uid, pid, mem in q("compute-apps=gpu_uuid,pid,used_gpu_memory"):
        apps = cards[slots[uid]]["apps"]
        if not pid.isdigit() or int(pid) <= 0 or pid in apps:
            raise ValueError("gpu process")
        apps[pid] = int(mem)
    return dict(ts=time.time(), cards=cards)


def sm_usage():
    """单进程 SM 活动率仅是负载提示，不能据此证明训练速度不变。"""
    p = sp.run(["nvidia-smi", "pmon", "-s", "u", "-c", "1"], check=True,
               timeout=10, capture_output=True, text=True)
    values = {"0": {}, "1": {}}
    for r in p.stdout.splitlines():
        if not r.strip() or r.lstrip().startswith("#"):
            continue
        slot, pid, kind, sm, *_ = r.split()
        if kind in ("C", "C+G") and pid.isdigit() and sm.isdigit():
            values[slot][pid] = int(sm)
    return values


def history(path):
    data = path.read_bytes()
    lines = data[:data.rfind(b"\n")+1].splitlines()
    return [json.loads(r) for r in lines]


def window(seq, seconds, now):
    # 包含刚越过起点的上一条，以便从实际首尾时戳核对持续时间。
    if not seq or now - seq[-1][0] > 10 or now < seq[-1][0]:
        return []
    i = len(seq)-1
    while i > 0 and seq[-1][0]-seq[i][0] < seconds:
        i -= 1
    points = seq[i:]
    if points[-1][0]-points[0][0] < seconds or any(
            not (0 < b[0]-a[0] <= 8) for a, b in zip(points, points[1:])):
        return []
    return points


def baseline(samples, slot, now):
    rows = window([(r["ts"], r["cards"][slot]) for r in samples], 600, now)
    if len(rows) < 120:
        return None
    sets = {tuple(c["apps"]) for _, c in rows}
    if len(sets) != 1 or len(next(iter(sets))) != 1:
        return None
    pid, = next(iter(sets))
    mem = min(c["free"] for _, c in rows)
    u = [c["use"] for _, c in rows]
    if mem < 64000 or not all(0 <= x <= 100 for x in u) or sum(u) > 30*len(u):
        return None
    return dict(pid=pid, samples=len(rows), start=rows[0][0], end=rows[-1][0],
                min_free=mem, mean=statistics.mean(u), median=statistics.median(u),
                peak90=sum(x >= 90 for x in u))


class Guard:
    """初始授权只适用于同一外部进程。进程变更后仅允许恢复空卡模式。"""
    def __init__(self, grant):
        self.grant = grant
        self.recent = []
        self.first = None
        self.last = None
        self.recover_until = 0.
        self.veto = False
        self.absent = False
        self.misses = 0

    def capacity(self, now, card, own, sm):
        ext = sorted(set(card["apps"])-set(own))
        report = dict(other_processes=len(ext), free_mib=card["free"], use=card["use"],
                      shared=bool(ext), sm=None, reason="ok")
        def hold(reason):
            report["reason"] = reason
            return 0, report
        if not ext:
            self.absent = True
            if card["free"] < (16000 if own else 64000) or (not own and card["use"] > 10):
                return hold("busy without compute PID")
            return 2, report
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
        self.last = now
        value = sm.get(ext[0])
        report["sm"] = value
        if value is None:
            self.recover_until = now+120
            self.misses += 1
            if self.misses >= 3:
                self.veto = True
            return hold("missing process measurement")
        check(0 <= value <= 100, "SM reading")
        self.misses = 0
        self.recent.append((now, value))
        self.recent = [z for z in self.recent if now-z[0] <= 135]
        active = window(self.recent, 120, now)
        if self.recover_until > now or (not active and now-self.first >= 120):
            return hold("stale window")
        if active:
            other = [v for _, v in active]
            report["sm120"] = statistics.mean(other)
            if report["sm120"] > 60:
                self.veto = True
            if report["sm120"] > 30:
                return hold("recent external activity")
        if self.veto:
            return hold("shared mode suspended")
        if not own and (value > 30 or card["use"] > 30):
            return hold("busy at launch")
        if len(own) > 1:
            return hold("drain")
        return 1, report


def classify(card, owned):
    """显存急降时释放本组上下文，不向任何外部 PID 发信号。"""
    used = [card["apps"][pid] for pid in owned if pid in card["apps"]]
    if owned and card["free"] < 16000:
        return "emergency"
    if max(used, default=0) > 8192:
        return "oversize"
    return "normal"
