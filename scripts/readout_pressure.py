"""04o 同卡共用记录的匿名审计。只核对起止时间和负载，训练分数不进入输出。"""
import hashlib

from direct_export import read
from gin_noise import require
from gin_noise_sources import lf
from readout_audit import registration, verified


def summarize(root, commit):
    frozen = verified(root, commit)
    require(not (root/"failed").exists() and not any((root/f"pause{c}").exists() for c in (0, 1)),
            "有中断记录，不能按连续流程归档")
    records = {}
    groups = [registration(root, commit, step) for step in ("screen", "confirm")]
    for job, reg in [(j, r) for g, r in groups for j in g]:
        row = read(root/"training"/(job.key+".json"))
        n = row["epochs"]
        stamps = [("start", 0)] + [("epoch", k) for k in range(20, n+1, 20)]
        stamps.extend([("reload", n), ("end", n)])
        last = reg["start_ns"]
        for stage, epoch in stamps:
            name = f"{job.key}-{stage}-{epoch}.json"
            event = read(root/"pressure"/name)
            require(event["card"] == (job.seed-1) % 2 and event["key"] == job.key
                    and event["stage"] == stage and event["epoch"] == epoch
                    and last < event["begin_ns"] <= event["end_ns"] < frozen["frozen_ns"]
                    and event["reason"] is None and 1 <= len(event["checks"]) <= 2,
                    "未通过的压力检查或记录错位")
            last = event["end_ns"]
            require(all(event["begin_ns"] <= p["ns"] <= last and p["free"] >= 12*1024
                        for p in event["checks"]), "采样时间或显存不符")
            p = event["checks"][-1]
            require((p["sm"] == 0 and p["loads"] == 0)
                    or (p["sm"] <= 25 and p["loads"] <= 8*1024 and p["free"] >= 16*1024
                        and (p["ratio"] is None or p["ratio"] <= 1.5)), "末次采样未达到放行条件")
            records[name] = event
    require({p.name for p in (root/"pressure").iterdir()} == set(records), "压力文件清单变化")
    digest = hashlib.sha256()
    for name in sorted(records):
        digest.update((lf(root/"pressure"/name)+"  "+name+"\n").encode("utf8"))
    out = []
    for card in (0, 1):
        rows = [r for r in records.values() if r["card"] == card]
        points = [c for r in rows for c in r["checks"]]
        ext = [p for p in points if p["sm"] or p["loads"]]
        out.append(dict(card=card, events=len(rows), checks=len(points),
                        rechecked=sum(len(r["checks"]) > 1 for r in rows),
                        min_free_mib=min(p["free"] for p in points),
                        external_samples=len(ext), first_external_ns=min((p["ns"] for p in ext), default=None),
                        last_external_ns=max((p["ns"] for p in ext), default=None),
                        max_external_mib=max((p["loads"] for p in ext), default=0),
                        max_external_sm=max((p["sm"] for p in ext), default=0.)))
    return dict(commit=commit, frozen=lf(root/"frozen.json"), events=len(records),
                manifest_sha256=digest.hexdigest(), cards=out)
