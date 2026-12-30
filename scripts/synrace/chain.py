"""独立的端到端干运行，在新的临时工作区中完成真实的文件隔离与经典压力检查。"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import time

from .common import (NEURAL, SPLITS, UNITS, allow_only, check, date, fetch, filehash,
                     label, private, record, write)
from .dispatch import queues, target
from .recording import location, sources


def fake_data(work, task, bag):
    from .probe import sample
    key = label(task, bag)
    meta = {}
    path = work / "sets" / key
    path.mkdir(mode=0o700, parents=True)
    # 不同于正式数据，包内标签是与行号奇偶有关的人工占位信号，绝不解读得分。
    for phase, n in (("train", 64), ("validation", 32)):
        graphs, y = sample(n, 9220+n)
        meta[phase] = dict(sha=record(path/(phase+".json"), list(zip(graphs, y, strict=True))))
    h = {}
    p = work / "blind" / task
    p.mkdir(mode=0o700, parents=True)
    from .common import encode
    for i, part in enumerate(SPLITS):
        docs, _ = sample(16, 9401+i)
        h[part] = write(p/(part+".jsonl"), b"".join(encode(doc) for doc in docs))
    return meta, h


def job(home, phase, model):
    from .process import run
    work = home / "fake"
    out = work/("fit" if phase == "fit" else "pred")/"M-0"/model
    other = work/"sets"/"M-0" if phase == "fit" else work/"fit"/"M-0"/model
    allowed = [out, other] if phase == "fit" else [out, other, work/"blind"/"M"]
    allow_only(Path(os.environ["D"]), work, allowed)
    denied = work/"forbidden"
    for p in (denied, work/("blind" if phase == "fit" else "sets")/"forbidden"):
        try:
            p.read_bytes()
        except PermissionError:
            continue
        raise AssertionError("file boundary")
    meta = fetch(out/"assignment.json")
    result = run(phase, "M", 0, model, out, work, meta["inputs"], "cpu", (64, 32, (16, 4, 2)))
    record(out/"complete.json", result)


def classic_pressure(dest):
    import numpy as np
    from . import classic
    from .probe import sample
    from .audit_fit import validate_classic
    folder = dest/"cpu_stress"
    folder.mkdir(mode=0o700)
    # 全尺寸、杂乱度数和颜色，独立于任何正式数据或任务规则。
    start = time.monotonic()
    tv = sample(2048, 9667, True), sample(512, 9668, True)
    rng = np.random.default_rng(9670)
    for _, labels in tv:
        rng.shuffle(labels)
    info = classic.fit("R", 8, tv, folder)
    n = validate_classic("R", 8, info, folder)
    return dict(fits=n, seconds=round(time.monotonic()-start, 2),
                slowest_case_seconds=max(r["seconds"] for d in info.values() for r in d["grid"]))


def main():
    s, _, rev = location()
    args = sys.argv[1:]
    if args[0] == "job":
        job(s/"probes"/args[1], args[2], args[3])
        return
    check(args[0] in ("chain", "cpu_stress") and args[1].isalnum(), "check scope")
    tag = args[1]
    out = s/"probes"/tag
    out.mkdir(mode=0o700)
    start = time.monotonic()
    report = dict(mode=args[0], start=date(), formal_data=False, code=rev, sources=sources())
    if args[0] == "cpu_stress":
        report["stress"] = classic_pressure(out)
    else:
        work = out/"fake"
        spec, h = fake_data(work, "M", 0)
        cpu, gpu = queues()
        check(len(cpu) == len(set(cpu)) == 36 and len(gpu) == len(set(gpu)) == 216,
              "scheduler")
        check(all(j[2] in NEURAL for j in gpu), "device restriction")
        hashes = {}
        for phase in ("fit", "blind"):
            for model in ("gin0", "classic"):
                folder = work/("fit" if phase == "fit" else "pred")/"M-0"/model
                folder.mkdir(mode=0o700, parents=True)
                inputs = spec if phase == "fit" else dict(graphs=h, fit=hashes[model])
                record(folder/"assignment.json", target(phase, "M", 0, model, rev, "", inputs))
                subprocess.run([sys.executable, "-B", "-m", "synrace.chain", "job", tag,
                                phase, model], check=True, stdin=subprocess.DEVNULL)
                done = fetch(folder/"complete.json")
                if phase == "fit":
                    hashes[model] = done["sha"]
                else:
                    private(folder/"prediction.json", 0)
                    check(done["models"] == (3 if model == "classic" else 2), "blind models")
        report.update(separate_processes=True, ordered=True, seal=True, units=252)
    report.update(finished=date(), seconds=round(time.monotonic()-start, 3), success=True)
    print("passed", record(out/"receipt.json", report), flush=True)


if __name__ == "__main__":
    main()
