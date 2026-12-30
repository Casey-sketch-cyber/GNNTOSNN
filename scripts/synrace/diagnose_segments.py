"""多段训练的事后核对。只输出匿名汇总和凭据摘要，监控原件留在个人服务器。"""
from __future__ import annotations

import sys

from .common import GRID, check, date, digest, encode, fetch, filehash, label, write
from .diagnose import check_fit, diagnose, extract, supplemental
from .continue_fit import FIT, OLD, PREP
from .ledger import SECOND, TEST2, snapshot
from .recording import finish, location, probes, sources, stamp
from .report_io import reports_for

RESOURCE_TEST = "e8c29a5b327bdbdf52ad1981f84737f6593155d2d5fd157dff1c46f0393b31d7"
RESOURCE_REV = "1c0271bb353db00e1914e0c4cc94e77398be81c9"


def details(work, head, fit):
    check(head["training"] == FIT == fit["code"] and head["prepared"] == PREP == fit["prepared_sha"]
          and head["next_index"] == 216 and len(head["rows"]) == 252 and
          head["segments"][-1]["stop"] == "complete", "sealed head")
    counts = {k: 0 for k in ("shared", "idle", "classic")}
    pilots = []
    intervals = []
    for index, item in enumerate(head["rows"]):
        t, b, alg = item["job"]
        tag = label(t, b)
        unit = work/"fit"/tag/alg
        actual = fit["workers"][tag][alg]
        check(item["device"] == actual["device"] and
              item["hashes"]["fit.json"] == actual["sha"] and
              item["hashes"]["done.json"] == digest(encode(actual)), "receipt binding")
        if alg == "classic":
            counts["classic"] += 1
            continue
        info = fetch(unit/"resources.json", item["hashes"]["resources.json"])
        counts["shared" if info["shared"] else "idle"] += 1
        if info["pilot"]:
            pilots.append(index-36)
    check(counts["classic"] == 36 and counts["shared"] + counts["idle"] == 216, "job totals")
    # 首次试用的资源门未通过。第二段原控制器在首项通过后才允许后续派发。
    check(pilots[:2] == [0, 1] and head["segments"][0]["end"] >= 3 and
          head["segments"][0]["code"] == SECOND, "legacy trials")
    outcomes = {0: False, 1: True}
    for n, span in enumerate(head["segments"]):
        # 索引从 0 起，end 是下个区间开始位置。0 号另列。
        row = {k: span[k] for k in ("start", "end", "code", "stop", "evidence", "logs")}
        if n:
            stage = work/"segments"/f"seg{n:03d}"
            doc = fetch(stage/"end.json", row["evidence"]["end.json"])
            jobs = doc["jobs"]
            for entry in jobs:
                if entry["trial"]:
                    outcomes[entry["index"]] = entry["resource_pass"]
            check(all(isinstance(j["observed"], int) and j["observed"] >= 0 and
                      0 <= j["max_mib"] <= 8192 and
                      0 <= j["numeric"]+j["dash"] <= j["measures"] for j in jobs),
                  "measurement bounds")
            row.update(previous=span["previous"], states=doc["states"],
                       peak_sampled_mib=max((j["max_mib"] for j in jobs), default=None),
                       min_free_mib=min((j["min_free"] for j in jobs), default=None),
                       observations={k: sum(j[k] for j in jobs if j["shared"])
                                     for k in ("measures", "numeric", "dash")})
        intervals.append(row)
    check(sorted(outcomes) == pilots and all(type(x) is bool for x in outcomes.values()),
          "trial count")
    trials = [dict(index=j, job=head["rows"][j+36]["job"], training_pass=True,
                   resource_pass=outcomes[j]) for j in pilots]
    return dict(shared_schedule=True, first_controller=OLD, second_controller=SECOND,
                first_evidence=head["first"], prepared=PREP, training=FIT,
                prefix_37=head["prefix"], jobs=216, shared_jobs=counts["shared"],
                idle_jobs=counts["idle"], preserved_classic=counts["classic"], trials=trials,
                later_segments=intervals, final_states=head["states"])


def checks(s, head):
    tests = supplemental(s)
    additional = {"sharetest2": (SECOND, TEST2), "resourcetest1": (RESOURCE_REV, RESOURCE_TEST)}
    current = sources()
    for i, section in enumerate(head["segments"][1:], 1):
        root = s/"run1"/"segments"/f"seg{i:03d}"
        start = fetch(root/"start.json", section["evidence"]["start.json"])
        for name, h in start["source"].items():
            if name.startswith("scripts/"):
                check(current.get(name) == h, "segment code drift")
        key = start["test_dir"]
        version = (start["code"], start["test"])
        check(key == "segmenttest1" and (key not in additional or additional[key] == version),
              "unknown test")
        additional[key] = version
    for key, (rev, sha) in additional.items():
        doc = fetch(s/"probes"/key/"receipt.json", sha)
        check(doc["code"] == rev and doc.get("success", doc.get("ok")) is True
              and not doc["formal_data"], "mock provenance")
        tests[key] = dict(sha=sha, report=doc)
    return tests


def assemble(work, pre, fit, sha, sealed, head, tests, probes_in, doc):
    meta = extract(work, fit)
    flags, odd = diagnose(meta)
    audit = details(work, head, fit)
    audit["manifest"] = sealed
    evidence = dict(protocol=doc["spec"], probes=probes_in, receipt_sha=pre["probes"],
                    supplemental_synthetic=tests)
    payloads = {"preflight.json": encode(evidence), "fit-records.json": encode(meta)}
    refs = {name: digest(raw) for name, raw in payloads.items()}
    report = dict(fitted_sha=sha, prepared_sha=fit["prepared_sha"], files=refs, prepared=pre,
                  fitted=fit, diagnostics=flags, ineligible_nonchance=odd,
                  neural_grid=GRID, created=date(), code=doc["code"], teacher=None, resources=audit)
    payloads["training.json"] = encode(report)
    doc.update(fitted_sha=sha, files=refs, warnings=len(odd), manifest=sealed,
               report=digest(payloads["training.json"]))
    for buf in payloads.values():
        check(all(x not in buf for x in (b'"pid":', b'"pids":', b'"anchor":', b'"owners":',
                                         b'"origin":', b'/home/', b'/mnt/', b'"graphs":[',
                                         b'"edges":', b'"labels":[', b'"prediction":[',
                                         b'"predictions":[', b'"pairs":[')), "privacy")
    return payloads


def main():
    s, d, rev = location()
    expected, sealed, simulation = sys.argv[1:]
    work = s/"run1"
    check(not any((work/k).exists() for k in ("STOP", "blind", "pred", "diagnosed.json")), "phase")
    stub = fetch(s/"probes"/"deliverycheck1"/"receipt.json", simulation)
    check(stub["success"] and not stub["formal_data"] and stub["code"] == rev and
          stub["jobs"] == 252 and stub["rejected"] == 6 and stub["reports"] == 3 and
          stub["sources"] == sources(), "report test")
    doc = stamp("diagnosed", rev)
    pre, fit = check_fit(s, d, expected)
    reports = reports_for(s, ("preflight.json", "fit-records.json", "training.json"))
    head = fetch(work/"segments"/"sealed.json", sealed)
    check(head == snapshot(s, pre, archived=True) and digest(encode(head)) == sealed, "manifest")
    tests = checks(s, head)
    tests["deliverycheck1"] = dict(sha=simulation, report=stub)
    payloads = assemble(work, pre, fit, expected, sealed, head, tests, probes(s, pre["probes"]), doc)
    for name, raw in payloads.items():
        check(write(reports/name, raw) == digest(raw) == filehash(reports/name), "report verification")
    print("excluded raw nonchance", doc["warnings"], "counts", fit["counts"], flush=True)
    finish(s, doc)


if __name__ == "__main__":
    main()
