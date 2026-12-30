"""全部拟合及诊断封存后，逐模型对各自两份无标签图各预测一次。"""
from __future__ import annotations

import sys

from .common import (GROUPS, NEURAL, SPLITS, TASKS, UNITS, check, fetch, filehash, label,
                     private)
from .corpus import blind_inputs, inventory
from .diagnose import check_fit, diagnose, extract
from .dispatch import dispatch, resources, target, validate
from .launch import SLOTS
from .recording import check_record, finish, location, stamp
from .report_io import reports_for


def ready(s, d, sha):
    note = check_record(s, "diagnosed", sha)
    report = fetch(s/"reports"/"training.json", note["report"])
    pre, fit = check_fit(s, d, note["fitted_sha"])
    check(pre == report["prepared"] and fit == report["fitted"] and
          note["fitted_sha"] == report["fitted_sha"], "diagnosis binding")
    for name, h in note["files"].items():
        check(name in ("fit-records.json", "preflight.json"), "file reference")
        private(s/"reports"/name, 0o400)
        check(filehash(s/"reports"/name) == h, "file hash")
    data = extract(s/"run1", fit)
    check(data == fetch(s/"reports"/"fit-records.json"), "metadata")
    flags, warnings = diagnose(data)
    check(flags == report["diagnostics"] and warnings == report["ineligible_nonchance"]
          and len(warnings) == note["warnings"], "training flags")
    return fit, note


def sealed(work):
    files = {work/"blind"/t/(p+".jsonl") for t in TASKS for p in SPLITS}
    check(files == set((work/"blind").glob("*/*")), "blind input count")
    for path in files:
        private(path, 0)


def audit_blind(work, fit, obj, original):
    check(set(obj["graphs"]) == set(TASKS) and set(obj["workers"]) ==
          {label(t, b) for t, b in GROUPS}, "blind coverage")
    used = 0
    for t, b in GROUPS:
        key = label(t, b)
        graphs = obj["graphs"][t]
        check(graphs == {p: original["files"][f"{t}_{p}.graphs.jsonl"] for p in SPLITS},
              "input hashes")
        check(set(obj["workers"][key]) == set(UNITS), "incomplete predictions")
        for a in UNITS:
            receipt = obj["workers"][key][a]
            device = receipt["device"]
            check(device in SLOTS if a in NEURAL else device == "", "prediction device")
            folder = work/"pred"/key/a
            inputs = {"graphs": graphs, "fit": fit["workers"][key][a]["sha"]}
            spec = target("blind", t, b, a, obj["code"], device, inputs)
            check(fetch(folder/"exit.json")["status"] == 0 and
                  validate(folder, spec) == receipt, "blind assignment")
            used += receipt["models"]
    check(used == 612, "confirmed predictors")
    sealed(work)
    return used


def main():
    s, d, rev = location()
    reports_for(s, ("scores.json", "prediction-audit.json", "recheck.json"))
    expected, = sys.argv[1:]
    work = s/"run1"
    check(not any((work/n).exists() for n in ("STOP", "blind", "pred", "predicted.json",
              "correct", "scored.json")), "blind phase already started or paused")
    fit, diag = ready(s, d, expected)
    doc = stamp("predicted", rev)
    doc.update(diagnosed_sha=expected, fitted_sha=diag["fitted_sha"], answers_opened=False,
               devices=[resources(k, set()) for k in SLOTS], per_card=2, cpu_slots=4)
    check(any(card["ok"] for card in doc["devices"]), "no available GPU")
    try:
        doc["graphs"] = blind_inputs(d, work)
        doc["workers"] = dispatch("blind", work, rev, SLOTS, 2, fits=fit["workers"],
                                  graphs=doc["graphs"])
    finally:
        for path in (work/"blind").glob("*/*.jsonl"):
            path.chmod(0)
            private(path, 0)
        inventory(d)
    doc["models"] = audit_blind(work, fit, doc, inventory(d))
    finish(s, doc)


if __name__ == "__main__":
    main()
