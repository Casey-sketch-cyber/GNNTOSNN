"""在所有训练封存后，逐段核实旧版、备用版、试用和报告演练。"""
from __future__ import annotations

import json
import sys

from . import diagnose_segments as legacy
from .common import check, digest, encode, fetch, filehash, write
from .diagnose import check_fit
from .recording import finish, location, probes, sources, stamp
from .report_io import reports_for
from .spare_ledger import ORIGINAL, TEST_DIR, snapshot

HANDOVER = "4c0863d74c4bb24cfd259156c6e67fbf5a9c6e8252b948016eed793b9f1b1aa0"
SPARE = "b8c5b16bda96b88189612c7d9bc0db4aadeacc20"
PROOFS = {
    "segmenttest1": (ORIGINAL, "36a167a366ad465d7783b42f57b1c9709a81dfcc99acd70022e0327cb8b6ae9c"),
    TEST_DIR: (SPARE, "b0420620561d81bad2b932a25f38ba315cdadad74c75609eda74df2521e0cc2b"),
    "deliverycheck1": ("6896fecfaca95ce6e66489ee94bcd303c685bb13",
                       "66a60f972af5ffbff4caedb553aee5e68ed89bc3287a545deeb3ae9277c42e45"),
}
TEST = "sparedelivery1"


def source_match(here, prior):
    for name, sha in prior.items():
        if name.startswith("scripts/"):
            check(here.get(name) == sha, "script changed")


def checks(s, head):
    spans = head["segments"]
    check(len(spans) >= 3 and spans[1]["code"] == ORIGINAL and spans[1]["stop"] == "idle"
          and spans[2]["previous"] == HANDOVER, "wrong handover")
    here = sources()
    tests = legacy.checks(s, dict(head, segments=spans[:2]))
    for i, part in enumerate(spans[1:], 1):
        path = s/"run1"/"segments"/f"seg{i:03d}"
        start = fetch(path/"start.json", part["evidence"]["start.json"])
        key = "segmenttest1" if i == 1 else TEST_DIR
        code, token = PROOFS[key]
        check(start["test_dir"] == key and start["test"] == token
              and start["code"] == part["code"] == code, "segment and simulation mismatch")
        source_match(here, start["source"])
    for key in (TEST_DIR, "deliverycheck1"):
        code, token = PROOFS[key]
        mock = fetch(s/"probes"/key/"receipt.json", token)
        check(mock["code"] == code and mock["formal_data"] is False, "probe binding")
        source_match(here, mock["sources"])
        if key == TEST_DIR:
            check(mock["ok"] and mock["tests"] == dict(mixed=True, rows=252, suffix=213,
                                                       tamper_rejected=3), "spare test")
        else:
            check(mock["success"] and mock["jobs"] == 252 and mock["rejected"] == 6
                  and mock["reports"] == 3, "prior delivery test")
        tests[key] = dict(sha=token, report=mock)
    return tests


def breakdown(work, head, audit):
    """首项及旧队列共三项单列，编号段按原始记录分列。"""
    rows = []
    seen = {"0": False, "1": False}
    for i, span in enumerate(head["segments"][1:], 1):
        folder = work/"segments"/f"seg{i:03d}"
        log = fetch(folder/"end.json", span["evidence"]["end.json"])
        jobs = log["jobs"]
        trials = [j for j in jobs if j["trial"]]
        shared = sum(j["shared"] for j in jobs)
        used = {}
        if i >= 2:
            for card in seen:
                mark = log["states"][card]["used"]
                check(type(mark) is bool and (not seen[card] or mark), "restored allocation")
                count = sum(j["card"] == card for j in trials)
                check(count <= int(mark and not seen[card]) and
                      (count or not any(j["shared"] and j["card"] == card for j in jobs)),
                      "invalid shared allocation")
                seen[card] = used[card] = mark
        rows.append(dict(segment=i, controller="original" if i == 1 else "spare",
                         shared=shared, idle=len(jobs)-shared, trials=len(trials),
                         passed=sum(j["resource_pass"] for j in trials), used=used))
    check(head["segments"][0]["end"] == 3 and
          3+sum(r["shared"] for r in rows) == audit["shared_jobs"] and
          sum(r["idle"] for r in rows) == audit["idle_jobs"] and
          2+sum(r["trials"] for r in rows) == len(audit["trials"]) and
          seen == {k: v["used"] for k, v in head["states"].items()}, "segment totals")
    return dict(before_numbered=dict(shared=3, idle=0, trials=2, passed=1), numbered=rows)


def main():
    s, d, rev = location()
    expected, sealed, token = sys.argv[1:]
    work = s/"run1"
    check(not any((work/k).exists() for k in ("STOP", "blind", "pred", "diagnosed.json")), "phase")
    stub = fetch(s/"probes"/TEST/"receipt.json", token)
    check(stub["success"] and not stub["formal_data"] and stub["code"] == rev
          and stub["jobs"] == 252 and stub["reports"] == 3 and stub["segments"] == 3
          and stub["rejected"] == 8 and stub["sources"] == sources(), "delivery simulation")
    doc = stamp("diagnosed", rev)
    pre, fit = check_fit(s, d, expected)
    reports = reports_for(s, ("preflight.json", "fit-records.json", "training.json"))
    head = fetch(work/"segments"/"sealed.json", sealed)
    check(head == snapshot(s, pre, archived=True) and digest(encode(head)) == sealed, "manifest")
    tests = checks(s, head)
    tests[TEST] = dict(sha=token, report=stub)
    payloads = legacy.assemble(work, pre, fit, expected, sealed, head, tests,
                               probes(s, pre["probes"]), doc)
    report = json.loads(payloads["training.json"])
    audit = report["resources"]
    audit["breakdown"] = breakdown(work, head, audit)
    payloads["training.json"] = encode(report)
    doc["report"] = digest(payloads["training.json"])
    for raw in payloads.values():
        check(all(key not in raw for key in (b'"uid":', b'"pid":', b'"pids":', b'"anchor":',
              b'"owners":', b'"origin":', b'/home/', b'/mnt/', b'"graphs":[', b'"edges":',
              b'"labels":[', b'"prediction":[', b'"predictions":[', b'"pairs":[')), "privacy")
    for name, raw in payloads.items():
        check(write(reports/name, raw) == digest(raw) == filehash(reports/name), "report verification")
    print("excluded raw nonchance", doc["warnings"], "counts", fit["counts"], flush=True)
    finish(s, doc)


if __name__ == "__main__":
    main()
