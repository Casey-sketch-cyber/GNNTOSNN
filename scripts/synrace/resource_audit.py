"""训练完成后只核调度回执、单元摘要及资源记录，不读取留出数据。"""
from __future__ import annotations

import json

from .common import ROOT, check, fetch, filehash, label
from .continue_fit import (EVIDENCE, FIT, OLD, ORIGINAL_LOGS, PREFIX, PREP, STOP, check_code,
                           files, previous)
from .dispatch import queues
from .recording import sources


def timeline(events, tasks, offset):
    begins, ends = [], set()
    for row in events:
        if "start" in row:
            index = row["start"]
            check(index == len(begins)+offset, "start order")
            task = tasks[len(begins)]
            check(row["job"] == task["job"] and row["gpu"] == task["card"] and
                  row["shared"] == task["shared"], "launch metadata")
            if begins and tasks[0]["trial"]:
                check(offset in ends, "jobs started before successful trial")
            begins.append(index)
        elif "end" in row:
            index = row["end"]
            check(index in begins and index not in ends and row["completed"] == len(ends)+1,
                  "out of sequence")
            ends.add(index)
        elif "draining" in row:
            raise ValueError("recorded run failure")
        else:
            check("capacity" in row or 1 <= row.get("query_timeout", 0) < 3,
                  "unexpected monitor event")
    check(len(tasks) == len(begins) == len(ends), "queue boundaries")


def verify_rows(work, workers, tasks, expected, start):
    check(len(tasks) == len(expected), "suffix size")
    for j, (row, spec) in enumerate(zip(tasks, expected, strict=True), start):
        t, b, a = spec
        tag = label(t, b)
        folder = work/"fit"/tag/a
        res = fetch(folder/"resources.json")
        check(row["index"] == j and tuple(row["job"]) == spec and
              filehash(folder/"done.json") == row["done"] and
              row["card"] == workers[tag][a]["device"] == res["index"] and
              row["trial"] == res["pilot"] and row["shared"] == res["shared"] and
              res["training_version"] == FIT and res["scheduler"] == "shared-resume" and
              not (row["trial"] and j != start),
              "suffix identity")
        if row["shared"]:
            check(res["other_processes"] == 1 and res["clean"] >= 3 and
                  res["free_mib"] >= 64000 and res["use"] <= 30 and
                  (res["sm"] == "-" or 0 <= res["sm"] <= 30) and
                  row["numeric"]+row["dash"] <= row["measures"], "shared launch")
        else:
            check(res["other_processes"] == 0, "idle launch")


def assess(work, pre, fit, cfg, token):
    check(not (work/"STOP").exists(), "pending stop")
    old = previous(work, archived=True)
    out = work/"share2"
    doc = fetch(out/"finished.json")
    check(doc["prepared"] == fit["prepared_sha"] == PREP and
          doc["training"] == fit["code"] == pre["code"] == FIT and
          doc["controller"] == cfg and doc["mock"] == token and
          doc["previous"] == OLD and doc["old_evidence"] == EVIDENCE and
          doc["old_logs"] == ORIGINAL_LOGS and doc["stop"] == STOP and
          doc["first_training"] is True and doc["first_resource_pass"] is False,
          "original trial provenance")
    check(all(doc[k] == v for k, v in fetch(out/"start.json").items()), "controller start")
    check_code(ROOT.parent/("c-"+cfg), doc["source"])
    here = sources()
    for name, h in doc["source"].items():
        if name.startswith("scripts/"):
            check(here.get(name) == h, "supplemental source drift")
    mock = fetch(work.parent/"probes"/"sharetest2"/"receipt.json", token)
    check(mock["sources"] == doc["source"] and mock["ok"] is True and
          mock["formal_data"] is False and mock["code"] == cfg, "verified simulation")
    cpu, gpu = queues()
    check(doc["prefix"] == files(work, cpu+gpu[:1]) == PREFIX, "original jobs")
    check({label(t, b): filehash(work/"fit"/label(t, b)/a/"done.json")
           for t, b, a in cpu} == doc["cpu"], "classic")
    f0 = work/"fit"/"M-8"/"gcn"
    resource = fetch(f0/"resources.json")
    check(resource["pilot"] and resource["shared"] and resource["other_processes"] == 1 and
          resource["index"] == fit["workers"]["M-8"]["gcn"]["device"] == "0" and
          fetch(f0/"done.json") == fit["workers"]["M-8"]["gcn"], "original unit")
    check(filehash(out/"window.json") == doc["baseline"] and
          filehash(out/"monitor.jsonl") == doc["sampling_sha"], "queues")
    from .resource_pair import admission
    window = fetch(out/"window.json", doc["baseline"])
    # 准入时点必在两个采样序列最后一项之后；按较新的末项时刻复原稳定性判定。
    check(set(doc["grants"]) == {"0", "1"}, "grant devices")
    if any(doc["grants"].values()):
        check(window["gpu"] and window["sm"], "missing samples")
        latest = max(window["gpu"][-1]["ts"], window["sm"][-1]["ts"])
        stable = admission(window, old["grants"], latest)
        check(all(not g or stable[k] == g for k, g in doc["grants"].items()), "admission")
    tasks = sorted(doc["jobs"], key=lambda r: r["index"])
    check(all(not j["shared"] or doc["grants"][j["card"]] for j in tasks),
          "shared on unapproved card")
    verify_rows(work, fit["workers"], tasks, gpu[1:], 1)
    with (out/"monitor.jsonl").open("rb") as handle:
        timeline((json.loads(line) for line in handle), tasks, 1)
    pilot = doc["pilot"]
    if pilot.get("idle_only"):
        check(not any(r["shared"] or r["trial"] for r in tasks), "idle only")
    else:
        check(tasks[0]["trial"] and tasks[0]["shared"] and pilot["observed"] > 0 and
              0 < pilot["max_mib"] <= 8192 and pilot["min_free"] >= 64000 and
              pilot == {k: v for k, v in tasks[0].items() if k != "done"}, "second trial")
    # 限定导出的键。两段控制程序在不同时间开始，首例失败不化为成功记录。
    baseline = {slot: ({k: v for k, v in info.items() if k in
                ("start", "end", "mean", "samples", "peak90", "min_free", "median",
                 "precheck", "missing", "consecutive")} if info else None)
                for slot, info in doc["grants"].items()}
    coverage = {k: sum(j[k] for j in tasks if j["shared"]) for k in ("measures", "numeric", "dash")}
    return dict(shared_schedule=True, controller=cfg, training=FIT, test=token,
                suffix_shared_monitoring=coverage,
                receipt=filehash(out/"finished.json"), prefix_sha=PREFIX,
                first=dict(controller=OLD, start=old["start"], test=old["mock"],
                           log=EVIDENCE["share/monitor.jsonl"], training_pass=True,
                           resource_pass=False, job=gpu[0], done=filehash(f0/"done.json")),
                started=doc["start"], finished=doc["finished"], gpu_window=baseline,
                preserved_classic=len(cpu), pilot=pilot, jobs=len(tasks)+1,
                shared_jobs=1+sum(row["shared"] for row in tasks),
                suffix_peak_mib=max(row["max_mib"] for row in tasks),
                suffix_min_free_mib=min(row["min_free"] for row in tasks),
                evidence=doc["sampling_sha"])
