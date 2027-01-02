"""64 批统一筛选再确认。重用 05f 原始训练代码，不读取评估图。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import fcntl
from functools import lru_cache
import gc
import io
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import torch

from jointcount.classical import fit as classic
from jointcount.fit import choose, ensure_space
from jointcount.freeze import classic_summary, trace
from synrace.common import schedule
from synrace.neural import Bank, conf
from synrace.train import fit_one
from .design import (BATCHES, CLASSIC, GRID, NEURAL, check, data_paths, environment, fetch,
                     filehash, jobs, locate, locked, read_bag, record, run_seed, seal,
                     sources, uid, validate_origin, verify, where)


def configure(root, head, meta):
    global ROOT, HEAD, META, PERMITTED
    ROOT, HEAD, META, PERMITTED = root, head, meta, set()
    conf("cpu")
    torch.set_num_interop_threads(1)

    def allow(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        path = Path(os.path.realpath(os.fsdecode(args[0])))
        if path.is_relative_to(ROOT) and path.parts[len(ROOT.parts):len(ROOT.parts)+1] in (
                ("bags",), ("blind",), ("models",)):
            if not any(path.is_relative_to(z) for z in PERMITTED):
                raise PermissionError("wrong training package")
    sys.addaudithook(allow)


@lru_cache(maxsize=1)
def tensors(b):
    tr, va = read_bag(ROOT, META, b)
    bank = Bank(*tr, "cpu")
    return bank, bank.fixed(), Bank(*va, "cpu").fixed()


def train(item):
    key, grid = item
    b, a, _ = key
    start, p = run_seed(key), where(ROOT, key)
    PERMITTED.clear()
    PERMITTED.update([p.parent, *data_paths(ROOT, b)])
    p.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    check(not p.exists() and not p.with_suffix(".receipt").exists(), "overwrite")
    claim = record(p.with_suffix(".claim"), dict(key=key, commit=HEAD, grid=grid, seed=start,
                                                 begin=time.time_ns()))
    if a in CLASSIC:
        with redirect_stdout(io.StringIO()):
            row = classic(a, read_bag(ROOT, META, b), start, p)
        gc.collect()
    else:
        row = fit_one(a, grid, start, *tensors(b), p, schedule(0))
    sha = record(p.with_suffix(".receipt"), dict(key=key, commit=HEAD, claim=claim, result=row))
    return uid(key), sha


def audit(root, head, key, grid):
    p = where(root, key)
    row = fetch(p.with_suffix(".receipt"))
    claim = fetch(p.with_suffix(".claim"), row["claim"])
    data = row["result"]
    check(tuple(row["key"]) == tuple(claim["key"]) == key
          and row["commit"] == claim["commit"] == head and claim["grid"] == grid
          and claim["seed"] == data["seed"] == run_seed(key)
          and filehash(p) == data["model_sha"], "model receipt mismatch")
    if key[1] in CLASSIC:
        check(grid is None, "classic grid identifier")
        return classic_summary(key[1], data, run_seed(key), 0)
    curve = fetch(p.with_suffix(".json"), data["curve_sha"])
    trace(data, curve, "C2", 0, grid, run_seed(key))
    return data


def selections(root, head):
    return {str(b): {a: choose([audit(root, head, (b, a, f"s{g}"), g) for g in range(8)])
                     for a in NEURAL} for b in BATCHES}


def selected(key, picks):
    b, a, r = key
    if a in CLASSIC:
        return None
    if r.startswith("s"):
        return int(r[1:])
    return picks[str(b)][a]


def provenance(root, stage):
    return {uid(k): filehash(where(root, k).with_suffix(".receipt")) for k in jobs(stage)}


def run_stage(root, head, meta, stage, workers, resume):
    picks = None
    if stage == "confirm":
        source = verify(root, "screen")
        picks = selections(root, head)
        check(source["choices"] == picks and source["commit"] == head and
              source["receipts"] == provenance(root, "screen"), "search changed")
    todo = []
    for key in jobs(stage):
        p = where(root, key)
        grid = selected(key, picks)
        if p.with_suffix(".receipt").exists():
            check(resume, "unexpected receipt")
            audit(root, head, key, grid)
        else:
            check(not any(f.exists() for f in (p, p.with_suffix(".claim"), p.with_suffix(".json"))),
                  "partial training, retain for inspection")
            todo.append((key, grid))
    print(stage, "pending", len(todo), "workers", workers, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                             initializer=configure, initargs=(root, head, meta)) as pool:
        futures = [pool.submit(train, item) for item in todo]
        try:
            for i, f in enumerate(as_completed(futures), 1):
                key, code = f.result()
                if i % 25 == 0 or i in (1, len(todo)):
                    ensure_space(root)
                    print(stage, i, "of", len(todo), key, code[:10], flush=True)
        except BaseException:
            for f in futures:
                f.cancel()
            raise
    locked(root)
    if stage == "screen":
        picks = selections(root, head)
    receipts = provenance(root, stage)
    check(len(receipts) == (3328 if stage == "screen" else 768), "job count")
    seal(root, stage, dict(commit=head, receipts=receipts, choices=picks))
    print(stage, "complete", len(receipts), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run"])
    parser.add_argument("--workers", type=int, required=True, choices=range(1, 33))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root, head = locate()
    with (root/"fit.lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_space(root)
        locked(root)
        meta = validate_origin(root, "prepared")
        check(meta["unique_new"] == 43008 and meta["overlap"] == 0 and
              set(meta["batches"]) == set(map(str, BATCHES)), "incomplete preparation")
        reg = dict(commit=head, source=sources(), input=filehash(root/"prepared.json"),
                   versions=environment(), device="cpu", teacher=None, study="05h",
                   grid=[list(x) for x in GRID], budget=list(schedule(0)))
        if args.resume:
            check(reg == verify(root, "registered"), "fit registration")
        else:
            seal(root, "registered", reg)
        for stage in ("screen", "confirm"):
            if (root/(stage+".json")).exists():
                check(args.resume and verify(root, stage)["commit"] == head, "already completed")
                continue
            run_stage(root, head, meta, stage, args.workers, args.resume)


if __name__ == "__main__":
    main()
