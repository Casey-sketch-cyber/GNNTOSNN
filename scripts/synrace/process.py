"""每个任务、训练包与神经族（或一组经典方法）一个进程。"""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time

from .common import (GROUPS, SPLITS, TRAD, UNITS, allow_only, check, count, date,
                     digest, fetch, label, labelset, private, read, record)


def run(scope, t, bag, alg, dest, work, meta, device, demo=None):
    if scope == "fit":
        # 按份接收图和监督信号。多次确认在同一进程内重置环境、模型和优化器。
        from .audit_fit import validate_classic, validate_neural
        sets = work / "sets" / label(t, bag)
        tv = [labelset(fetch(sets/(part+".json"), meta[part]["sha"]))
              for part in ("train", "validation")]
        if alg == "classic":
            from .classic import fit
            data = fit(t, bag, tv, dest)
            tried = validate_classic(t, bag, data, dest, demo)
        else:
            from .train import train_bag
            data = train_bag(t, bag, alg, tv, dest, device,
                             trial_budget=None if demo is None else demo[2])
            tried = validate_neural(t, bag, alg, data, dest, demo)
        result_sha = record(dest / "fit.json", data)
        return dict(tried=tried, sha=result_sha)

    check(scope == "blind", "phase")
    folder = work / "fit" / label(t, bag) / alg
    state = fetch(folder/"fit.json", meta["fit"])
    parts = {s: [json.loads(line) for line in
                 read(work/"blind"/t/(s+".jsonl"), meta["graphs"][s]).splitlines()]
             for s in SPLITS}
    for graphs in parts.values():
        check((demo is not None or len(graphs) == 512) and
              all(set(g) == {"x", "edges"} for g in graphs), "blind rows")
    if alg == "classic":
        from .classic import blind
        result = blind(state, folder, parts)
    else:
        from .train import blind_bag
        result = blind_bag(alg, state, folder, parts, device)
    check(set(result) == set(SPLITS), "two blind partitions")
    expected = set(TRAD) if alg == "classic" else {alg}
    for part, outputs in result.items():
        check(set(outputs) == expected, "blind algorithm")
        for key, models in outputs.items():
            check(len(models) == (1 if key in TRAD else count(bag)), "blind seeds")
            for row in models:
                check(len(row) == len(parts[part]) and all(type(v) is int and v in (0, 1)
                      for v in row), "blind output")
    return dict(sha=record(dest / "prediction.json", result, 0), models=sum(
        len(v) for v in result["held"].values()))


def main():
    phase, t, number, alg, token = sys.argv[1:]
    bag = int(number)
    check(phase in ("fit", "blind") and (t, bag) in GROUPS and alg in UNITS, "assignment")
    work = Path(os.environ["S"]) / "run1"
    source = Path(os.environ["D"])
    key = label(t, bag)
    dest = work / ("fit" if phase == "fit" else "pred") / key / alg
    paths = [dest]
    if phase == "fit":
        paths.append(work/"sets"/key)
    else:
        paths.extend([work/"fit"/key/alg, work/"blind"/t])
    allow_only(source, work, paths)
    spec = fetch(dest / "assignment.json", token)
    check([phase, t, bag, alg, os.environ["REV"]] == spec["target"], "worker identity")
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    check(gpu == spec["device"] and (gpu == "" if alg == "classic" else gpu in ("0", "1")),
          "wrong mask")
    check(sys.dont_write_bytecode and os.environ["OMP_NUM_THREADS"] ==
          os.environ["OPENBLAS_NUM_THREADS"] == os.environ["MKL_NUM_THREADS"] ==
          os.environ["NUMEXPR_NUM_THREADS"] == "1", "single thread")
    start = time.monotonic()
    at = date()
    result = run(phase, t, bag, alg, dest, work, spec["inputs"],
                 "cpu" if alg == "classic" else "cuda")
    result.update(start=at, finish=date(), seconds=round(time.monotonic()-start, 4),
                  assignment=token, device=gpu, target=spec["target"])
    if gpu:
        import torch
        result.update(peak_mib=round(torch.cuda.max_memory_allocated()/1024**2, 2),
                      gpu_name=torch.cuda.get_device_name())
    record(dest / "done.json", result)
    print("done", key, alg, result["seconds"], flush=True)


if __name__ == "__main__":
    main()
