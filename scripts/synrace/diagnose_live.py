"""仅在双段训练全部验收后执行。诊断与预检按原口径，额外核实旧首例和完整后缀。"""
import sys

from .common import GRID, check, date, digest, encode, fetch, write
from .diagnose import check_fit, diagnose, extract, supplemental
from .recording import finish, location, probes, sources, stamp
from .report_io import reports_for
from .resource_audit import assess

CONTROL = "8003763da3c01da348f962e5679cb83217a35eae"
TEST = "575387a84e4b73072ec0e8c517e06a7f053cc3ae12e91a265b62c1511f620ffb"


def main():
    s, d, rev = location()
    expected, simulated = sys.argv[1:]
    test = fetch(s/"probes"/"resourcetest1"/"receipt.json", simulated)
    check(test["code"] == rev and test["sources"] == sources() and
          test["success"] is True and test["formal_data"] is False and
          test["jobs"] == 216 and test["suffix"] == 215 and test["rejected"] == 9
          and test["entry"] is True, "resource simulation")
    work = s/"run1"
    check(not any((work/k).exists() for k in ("blind", "pred", "diagnosed.json")), "phase")
    doc = stamp("diagnosed", rev)
    pre, fit = check_fit(s, d, expected)
    reports = reports_for(s, ("preflight.json", "fit-records.json", "training.json"))
    meta = extract(work, fit)
    flags, odd = diagnose(meta)
    resources = assess(work, pre, fit, CONTROL, TEST)
    inputs = probes(s, pre["probes"])
    evidence = dict(protocol=doc["spec"], probes=inputs, receipt_sha=pre["probes"],
                    supplemental_synthetic=supplemental(s))
    # 只附明确允许的模拟回执。它不含实际进程标识。
    evidence["supplemental_synthetic"]["sharetest2"] = dict(
        sha=TEST, report=fetch(s/"probes"/"sharetest2"/"receipt.json", TEST))
    evidence["supplemental_synthetic"]["resourcetest1"] = dict(sha=simulated, report=test)
    payloads = {"preflight.json": encode(evidence), "fit-records.json": encode(meta)}
    receipts = {name: digest(raw) for name, raw in payloads.items()}
    report = dict(fitted_sha=expected, prepared_sha=fit["prepared_sha"], files=receipts,
                  prepared=pre, fitted=fit, diagnostics=flags, ineligible_nonchance=odd,
                  neural_grid=GRID, created=date(), code=rev, teacher=None,
                  resources=resources)
    payloads["training.json"] = encode(report)
    doc.update(fitted_sha=expected, files=receipts, warnings=len(odd),
               report=digest(payloads["training.json"]), resource_test=simulated)
    for name, raw in payloads.items():
        check(write(reports/name, raw) == digest(raw), "report")
    print("excluded raw nonchance", len(odd), "counts", fit["counts"], flush=True)
    finish(s, doc)


if __name__ == "__main__":
    main()
