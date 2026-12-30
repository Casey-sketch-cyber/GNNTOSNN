"""在揭盲前冻结诊断，并只在报告区输出拟合元数据，禁止输出逐图信息。"""
from __future__ import annotations

import sys

from .common import (ALL, GRID, GROUPS, NEURAL, TASKS, TRAD, UNITS, check, date, fetch,
                     filehash, label, private, record)
from .corpus import inventory
from .launch import recheck
from .recording import check_record, finish, location, probes, sources, stamp
from .report_io import reports_for


EXTRA = {
    "cpuplan1": ("6a6561ae351fc9342a868b85e1f5fe9447c876e8",
                 "cad2685747c3b4e43baa191d791d0a76fceb78ed030f2f379b058283ad6f7b08"),
    "sharetest1": ("5fcdc19335e1d0a04255034ac6d8f50b416b6fa8",
                   "ecfb04645b0a405738c87297519964bb0b2d46a8a32d54d2c3fd909f2eef78a8"),
    "scoresim1": ("1969231ce0df112d68ca2e4948c5b8b882708621",
                  "ff6f2e66905e4e99e7b0fd3320294e6d76b1b15419ee4cb108526aa4c3c2e3d7"),
    "scoresim2": ("fb8992dca874b6c276eac2722542996d483e6d52",
                  "e580d7fd24a6fb08083e7e9cc633a09648bef9336d45d2e458d05518ea3259f2"),
}


def supplemental(s):
    """只记录独立人造检查。这些回执没有参与神经训练包的准备或选优。"""
    items = {}
    for key, (commit, sha) in EXTRA.items():
        obj = fetch(s/"probes"/key/"receipt.json", sha)
        check(obj["code"] == commit and obj.get("success", obj.get("ok")) is True and
              obj["formal_data"] is False, "supplemental checks")
        items[key] = {"sha": sha, "report": obj}
    return items


def extract(work, fit):
    out = {}
    for t, b in GROUPS:
        tag = label(t, b)
        out[tag] = {}
        for unit in UNITS:
            root = work/"fit"/tag/unit
            rec = fit["workers"][tag][unit]
            info = fetch(root/"fit.json", rec["sha"])
            if unit != "classic":
                out[tag][unit] = info
            else:
                for a in TRAD:
                    for trial in info[a]["grid"]:
                        trial.pop("trace", None)
                    out[tag][a] = info[a]
    return out


def diagnose(data):
    flags = {}
    odd = []
    for t in TASKS:
        flags[t] = {}
        for size, bags in (("small", range(8)), ("full", [8])):
            flags[t][size] = {}
            for a in ALL:
                rows = [data[label(t, b)][a] for b in bags]
                selected = [r["chosen"] for r in rows]
                if a in NEURAL:
                    cutoff = 46 if size == "small" else 77
                    obs = [(r["t_size"], c) for r in rows for c in r["confirm"]]
                    total = len(obs)
                    late = sum(c["reason"] == "limit" and c["best_tick"] >= cutoff for _, c in obs)
                    low = sum(100*c["train"] <= 52*n for n, c in obs)
                    check(total == (16 if size == "small" else 5), "confirmation count")
                    item = dict(selected=selected, confirmations=total, low_train=low, late_best=late,
                                limited=bool(max(late, low)*2 >= total))
                    if t in ("B2", "B3") and a in ("sage", "gat"):
                        check(min(selected) >= 4, "ineligible selection")
                        for b, row in zip(bags, rows, strict=True):
                            for run in row["screen"][:4]:
                                if 2*run["valid"] != row["v_size"] or 2*run["train"] != row["t_size"]:
                                    odd.append(dict(task=t, bag=b, alg=a, grid=run["grid"],
                                                    valid=run["valid"], train=run["train"]))
                else:
                    limits = sum(r["limited"] for r in rows)
                    item = dict(selected=selected, limited_count=limits, packages=len(rows),
                                limited=bool(limits*2 >= len(rows)))
                    if a != "tree":
                        item["boundary"] = sum(r["boundary"] for r in rows)
                        item["tied_boundary"] = sum(r["boundary"] and not r["limited"] for r in rows)
                flags[t][size][a] = item
    return flags, odd


def check_fit(s, d, expected):
    work = s/"run1"
    fit = check_record(s, "fitted", expected)
    pre = check_record(s, "prepared", fit["prepared_sha"])
    check(pre["code"] == fit["code"] and pre["probes"] == fit["probes"] and
          pre["held_opened"] is False, "fit provenance")
    check(fit["counts"] == recheck(work, pre, fit), "complete fit")
    for t, b in GROUPS:
        for part in ("train", "validation"):
            private(work/"sets"/label(t, b)/(part+".json"), 0)
    inventory(d)
    return pre, fit


def verify_resources(work, fit, pre):
    share = work/"share"
    if not share.exists():
        return {"shared_schedule": False}
    receipt = fetch(share/"finished.json")
    check(receipt["prepared"] == fit["prepared_sha"] and receipt["training"] == fit["code"]
          and receipt["training"] == pre["code"], "controller chain")
    now = sources()
    for name, h in receipt["source"].items():
        if name.startswith("scripts/"):
            check(now.get(name) == h, "controller source drift")
    for name, field in (("window.json", "baseline"), ("stop-at-handoff.json", "stop"),
                        ("monitor.jsonl", "sampling_sha")):
        check(filehash(share/name) == receipt[field], "monitor evidence")
    first = fetch(share/"start.json")
    check(all(receipt[k] == val for k, val in first.items()), "controller start")
    for key, h in receipt["cpu"].items():
        check(filehash(work/"fit"/key/"classic"/"done.json") == h, "preserved classic")
    from .dispatch import queues
    jobs = sorted(receipt["jobs"], key=lambda row: row["index"])
    expected = queues()[1]
    check(len(receipt["cpu"]) == 36 and len(jobs) == len(expected) == 216,
          "controller counts")
    for j, (row, task) in enumerate(zip(jobs, expected, strict=True)):
        t, b, alg = task
        directory = work/"fit"/label(t, b)/alg
        check(row["index"] == j and tuple(row["job"]) == task and
              filehash(directory/"done.json") == row["done"] and
              row["card"] == fit["workers"][label(t, b)][alg]["device"],
              "queue continuity")
        resource = fetch(directory/"resources.json")
        check(row["trial"] == resource["pilot"] and row["shared"] == resource["shared"]
              and (not row["shared"] or resource["other_processes"] == 1), "resource match")
    # 不输出外部 PID、原监控日志或原始用户目录。
    return dict(shared_schedule=True, controller=receipt["controller"], training=fit["code"],
                receipt=filehash(share/"finished.json"), test=receipt["mock"],
                started=receipt["start"], finished=receipt["finished"],
                gpu_window={slot: ({k:v for k,v in info.items() if k != "pid"} if info else None)
                            for slot, info in receipt["grants"].items()},
                preserved_classic=len(receipt["cpu"]), pilot=receipt["pilot"],
                jobs=len(jobs), shared_jobs=sum(row["shared"] for row in jobs),
                measured_peak_mib=max(row["max_mib"] for row in jobs),
                min_available_mib=min(row["min_free"] for row in jobs),
                evidence=receipt["sampling_sha"])


def main():
    s, d, rev = location()
    expected, = sys.argv[1:]
    work = s/"run1"
    check(not any((work/k).exists() for k in ("blind", "pred", "diagnosed.json")), "phase")
    doc = stamp("diagnosed", rev)
    pre, fit = check_fit(s, d, expected)
    reports = reports_for(s, ("preflight.json", "fit-records.json", "training.json"))
    meta = extract(work, fit)
    flags, odd = diagnose(meta)
    resources = verify_resources(work, fit, pre)
    inputs = probes(s, pre["probes"])
    evidence = dict(protocol=doc["spec"], probes=inputs, receipt_sha=pre["probes"],
                    supplemental_synthetic=supplemental(s))
    # 回执只含环境、设备、时间、训练元数据、汇总数及各阶段文件摘要。
    receipts = {"preflight.json": record(reports/"preflight.json", evidence),
                "fit-records.json": record(reports/"fit-records.json", meta)}
    report = dict(fitted_sha=expected, prepared_sha=fit["prepared_sha"], files=receipts,
                  prepared=pre, fitted=fit, diagnostics=flags, ineligible_nonchance=odd,
                  neural_grid=GRID, created=date(), code=rev, teacher=None,
                  resources=resources)
    doc.update(fitted_sha=expected, files=receipts, warnings=len(odd),
               report=record(reports/"training.json", report))
    print("excluded raw nonchance", len(odd), "counts", fit["counts"], flush=True)
    finish(s, doc)


if __name__ == "__main__":
    main()
