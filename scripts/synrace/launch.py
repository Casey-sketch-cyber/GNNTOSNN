"""只准备训练、验证包并执行冻结的拟合清单，入口没有推断或计分模式。"""
from __future__ import annotations

import os
import sys

from .common import (GROUPS, NEURAL, UNITS, check, fetch, filehash, label, private)
from .corpus import inventory, prepare
from .dispatch import dispatch, resources, target, validate
from .recording import (PROBE, check_record, finish, location, probes, sources, stamp)

CHAIN = "ec7d18aa7ebf4218a7fbc2821a217592c750eda8"
PREVIOUS = {
    "cpu1": "c75bfe86036a6fa429ff8264fb204759c4906f7c51f904f0f0a251a5f4292689",
    "gpu1": "3d63c007bf7206c0ac5e6a8713a4addde9d024ad76a1466134e35c24b9d98e9c",
    "speeda00": "6a49436928c3cebc98fbb86134296ea4da6dad586e685516a4e6507bd9beaa5b",
    "speeda01": "9ac1f94364c5219b6d547635d046a595d926f040fa5d61c0de97da1956aa5d64",
    "speeda10": "bb4fc341bd822507f25592b4dc120636a7f357d6f49c216928fb0c9f03fa49a3",
    "speeda11": "0d3957380670fe0e720d76dcc0dc1a05310670cc4c5b66a024dfeb9ab99a57fd",
    "chain1": "c67600b5f4fcf57a934f56d1972fde79050dd496636f3734f1ba1ae4400e33d9",
    "classic1": "1656ce6fbd75343308beefaf049c122d01278b8fda8b1a77358042e5c806c970",
}
SLOTS = ["0", "1"]


def clearance(s, rev, token):
    check(len(token) == 64 and os.environ["CUDA_DEVICE_ORDER"] == "PCI_BUS_ID", "launch")
    results = probes(s, {**PREVIOUS, "schedule1": token})
    for k, r in results.items():
        expected = rev if k == "schedule1" else CHAIN if k in ("chain1", "classic1") else PROBE
        check(r["code"] == expected, "unreviewed probe")
    mock = results["schedule1"]
    check(mock["mode"] == "scheduler" and mock["sources"] == sources() and
          mock["raw_denied"] and mock["checks"] == dict(
              fit_jobs=252, blind_jobs=252, timeout_recovery=True, pause_resume=True,
              busy_cpu_only=True, third_timeout_stops=True, overlap_rejected=True, partial_failed=True,
              peak={"": 4, "0": 2, "1": 2}),
          "scheduler checks")
    check(results["classic1"]["stress"]["fits"] == 176 and results["chain1"]["seal"]
          and results["chain1"]["units"] == 252, "chain")
    cards = [resources(slot, set()) for slot in SLOTS]
    if not any(c["ok"] for c in cards):
        print("CPU jobs first, GPU jobs deferred until available", flush=True)
    return dict(probes={**PREVIOUS, "schedule1": token}, devices=cards)


def recheck(work, pre, fit):
    """可在预测前调用，不重载网络或做前向传播。"""
    seen = {label(t, b) for t, b in GROUPS}
    check(set(pre["sets"]) == set(fit["workers"]) == seen, "group coverage")
    counts = {"neural": 0, "classic": 0}
    for t, b in GROUPS:
        k = label(t, b)
        check(set(fit["workers"][k]) == set(UNITS), "unit coverage")
        for a, saved in fit["workers"][k].items():
            folder = work/"fit"/k/a
            dev = saved["device"]
            check(dev in SLOTS if a in NEURAL else dev == "", "worker device")
            check(fetch(folder/"exit.json")["status"] == 0, "worker exit")
            wanted = target("fit", t, b, a, fit["code"], dev, pre["sets"][k])
            check(validate(folder, wanted) == saved, "worker receipt")
            counts["neural" if a in NEURAL else "classic"] += saved["tried"]
    check(counts == {"neural": 2232, "classic": 6336}, "fit totals")
    return counts


def main():
    s, d, rev = location()
    cmd, token, *extra = sys.argv[1:]
    check((cmd == "start" and not extra) or (cmd == "resume" and len(extra) == 1),
          "fit-only action")
    work = s/"run1"
    info = clearance(s, rev, token)
    if cmd == "start":
        work.mkdir(mode=0o700)
        pre = stamp("prepared", rev)
        pre.update(info)
        pre.update(prepare(d, work))
        sha = finish(s, pre)
    else:
        sha, = extra
        pre = check_record(s, "prepared", sha)
        check(pre["code"] == rev and pre["probes"] == info["probes"] and
              not (work/"STOP").exists() and (work/"fit").is_dir(), "invalid resume")
    check(not any((work/n).exists() for n in ("fitted.json", "pred", "blind", "predicted.json")),
          "phase already closed")
    inventory(d)
    for k, batch in pre["sets"].items():
        for part, meta in batch.items():
            p = work/"sets"/k/(part+".json")
            private(p, 0o400)
            check(filehash(p) == meta["sha"], "package digest")
    fit = stamp("fitted", rev)
    fit.update(prepared_sha=sha, per_card=2, cpu_slots=4, **info)
    fit["workers"] = dispatch("fit", work, rev, SLOTS, 2, sets=pre["sets"])
    fit["counts"] = recheck(work, pre, fit)
    inventory(d)
    for path in (work/"sets").glob("*/*.json"):
        path.chmod(0)
        private(path, 0)
    finish(s, fit)


if __name__ == "__main__":
    main()
