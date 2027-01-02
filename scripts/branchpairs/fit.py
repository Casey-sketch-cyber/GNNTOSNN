"""D4 新编号拟合，计算节点内并行。已有凭据禁止覆盖，先筛选后用新编号确认。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import fcntl
from functools import lru_cache
from importlib.metadata import version
import io
import multiprocessing as mp
import os
from pathlib import Path
import sys
import time

import torch

from jointcount.fit import ensure_space
from jointcount.spec import seal, verify
from synrace.common import GRID, NEURAL, check, fetch, filehash, record, schedule
from synrace.neural import Bank, conf
from synrace.train import fit_one
from .classical import train
from .spec import (BAGS, CLASSIC, checked_root, choose, identifier, lock, seed,
                   source, tasks)


def inputs(root, data, b):
    tv = []
    for part, full in (("train", 2048), ("valid", 512)):
        name = f"{b}-{part}"
        x, y = fetch(root/"bags"/(name+".json"), data["task"]["files"][name])
        check(len(x) == len(y) == (full if b == 8 else full//16) == 2*sum(y)
              and set(y) == {0, 1}, "training set")
        tv.append((x, y))
    return tv


def provenance(root, full=True):
    lock(root)
    data = verify(root, "prepared")
    actual = source()
    check(all(actual[k] == v for k, v in data["source"].items())
          and all(version(k) == v for k, v in data["versions"].items()), "data provenance")
    if full:
        reg = verify(root, "registered")
        check(reg["input"] == filehash(root/"prepared.json") and
              all(actual[k] == v for k, v in reg["source"].items()), "training changed")
    return data


def path(root, key):
    return (root/"models"/identifier(*key)).with_suffix(".pkl" if key[1] in CLASSIC else ".pt")


def setup(root, head, data):
    global ROOT, HEAD, DATA, PERMITTED
    ROOT, HEAD, DATA, PERMITTED = root, head, data, set()
    conf("cpu")
    torch.set_num_interop_threads(1)
    # 从拟合工作进程禁止打开全部评估材料和其它训练包。
    def restrict(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        p = Path(os.path.realpath(os.fsdecode(args[0])))
        if any(p.is_relative_to(base/name) for base in (ROOT.parent, ROOT)
               for name in ("blind", "bags", "models", "predictions")):
            if not any(p.is_relative_to(target) for target in PERMITTED):
                raise PermissionError("fit isolation")
    sys.addaudithook(restrict)


@lru_cache(maxsize=1)
def banks(b):
    tr, va = inputs(ROOT, DATA, b)
    fit = Bank(*tr, "cpu")
    return fit, fit.fixed(), Bank(*va, "cpu").fixed()


def run(item):
    key, grid = item
    b, a, r = key
    dest = path(ROOT, key)
    PERMITTED.clear()
    PERMITTED.update([dest.parent, ROOT/"bags"/f"{b}-train.json", ROOT/"bags"/f"{b}-valid.json"])
    dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    check(not dest.exists() and not dest.with_suffix(".receipt").exists(), "existing fit")
    start = seed(b, r)
    claim = record(dest.with_suffix(".claim"), dict(commit=HEAD, key=key, seed=start,
                                                     grid=grid, begin=time.time_ns()))
    if a in CLASSIC:
        with redirect_stdout(io.StringIO()):
            entry = train(a, inputs(ROOT, DATA, b), start, dest)
    else:
        entry = fit_one(a, grid, start, *banks(b), dest, schedule(b))
    return identifier(*key), record(dest.with_suffix(".receipt"),
                                     dict(key=key, claim=claim, result=entry, commit=HEAD))


def receipt(root, head, key):
    dest = path(root, key)
    rec = fetch(dest.with_suffix(".receipt"))
    claim = fetch(dest.with_suffix(".claim"), rec["claim"])
    data = rec["result"]
    check(rec["commit"] == claim["commit"] == head and tuple(claim["key"]) == key ==
          tuple(rec["key"]) and data["seed"] == claim["seed"] == seed(key[0], key[2])
          and filehash(dest) == data["model_sha"], "fit binding")
    if key[1] in NEURAL:
        check(data["grid"] == claim["grid"] and
              data["curve_sha"] == filehash(dest.with_suffix(".json")), "curve or grid")
    return data


def choices(root, head):
    return {str(b): {a: choose(a, [receipt(root, head, (b, a, f"s{i}")) for i in range(8)])
                     for a in NEURAL} for b in BAGS}


def phase(root, head, data, name, workers, resume):
    screen = name == "screen"
    expected = 468 if screen else 126
    keys = list(tasks(name))
    check(len(keys) == len(set(keys)) == expected, "fit coverage")
    picked = None if screen else verify(root, "screen")["choices"]
    if not screen:
        check(picked == choices(root, head), "screening mismatch")
    todo = []
    for k in keys:
        b, a, r = k
        index = None if a in CLASSIC else int(r[1:]) if screen else picked[str(b)][a]
        dest = path(root, k)
        if dest.with_suffix(".receipt").exists():
            check(resume, "already trained")
            receipt(root, head, k)
        else:
            check(not dest.exists() and not dest.with_suffix(".claim").exists(), "partial run")
            todo.append((k, index))
    print(name, len(todo), "pending", flush=True)
    with ProcessPoolExecutor(max_workers=workers, initializer=setup, initargs=(root, head, data),
                             mp_context=mp.get_context("fork")) as pool:
        futures = [pool.submit(run, it) for it in todo]
        try:
            for i, job in enumerate(as_completed(futures), 1):
                label, value = job.result()
                if i == 1 or i % 10 == 0 or i == len(todo):
                    ensure_space(root)
                    print(name, i, "of", len(todo), label, value[:10], flush=True)
        except BaseException:
            for j in futures:
                j.cancel()
            raise
    checksums = {identifier(*k): filehash(path(root, k).with_suffix(".receipt")) for k in keys}
    if screen:
        picked = choices(root, head)
    lock(root)
    seal(root, name, dict(commit=head, receipts=checksums, choices=picked))
    print(name, "done", len(checksums), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("run",))
    parser.add_argument("--workers", choices=range(1, 33), type=int, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root, head = checked_root()
    with (root/"fit.lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_space(root)
        data = provenance(root, full=False)
        reg = dict(commit=head, input=filehash(root/"prepared.json"), grid=[list(x) for x in GRID],
                   source=source(), teacher=None, device="cpu")
        if args.resume:
            check(verify(root, "registered") == reg, "resume provenance")
        else:
            seal(root, "registered", reg)
        for kind in ("screen", "confirm"):
            if (root/(kind+".json")).exists():
                check(args.resume and verify(root, kind)["commit"] == head, "completed phase")
                continue
            phase(root, head, data, kind, args.workers, args.resume)


if __name__ == "__main__":
    main()
