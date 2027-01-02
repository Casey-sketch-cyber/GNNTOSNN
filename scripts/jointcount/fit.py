"""按工作编号排队。全部模型独立，分批并行不会影响随机流。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import redirect_stdout
import fcntl
from functools import lru_cache
import gc
from importlib.metadata import version
import io
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import sys
import time

import torch

from synrace.common import (GRID, NEURAL, check, count, digest, encode, fetch, filehash,
                            record, schedule)
from synrace.neural import Bank, conf
from synrace.train import fit_one
from .classical import fit as classic
from .spec import (BAGS, CLASSIC, TASKS, checkin, hashes, input_lock, seal, seed, verify)


def lookup(bag, algorithm, run):
    task, number = bag.split("-")
    b = int(number)
    start = seed(task, b)
    if algorithm in CLASSIC:
        check(run == "fixed", "bad classic id")
        return start, ".pkl"
    check(algorithm in NEURAL and run in tuple(f"s{i}" for i in range(8))
          + tuple(f"c{i}" for i in range(count(b))), "bad run id")
    return start+(int(run[1:])+1 if run.startswith("c") else 0), ".pt"


def candidates():
    for b in (8, *range(8)):
        for kind in CLASSIC:
            for task in TASKS:
                yield f"{task}-{b}", kind, "fixed"
    # 顺序只关乎资源，先交错耗时长的格子，避免最后只剩一项。
    for b in (8, *range(8)):
        for grid in range(len(GRID)):
            for kind in ("pna", "gat", "gineps", "sage", "gin0", "gcn"):
                for task in TASKS:
                    yield f"{task}-{b}", kind, f"s{grid}"


def confirmations():
    for b in (8, *range(8)):
        for i in range(count(b)):
            for alg in ("pna", "gat", "gineps", "sage", "gin0", "gcn"):
                for task in TASKS:
                    yield f"{task}-{b}", alg, f"c{i}"


def choose(scores):
    check([s["grid"] for s in scores] == list(range(len(GRID))), "incomplete grid")
    return min(scores, key=lambda s: (-s["valid"], s["loss"], s["grid"]))["grid"]


def paths(root, key):
    bag, alg, run = key
    _, suffix = lookup(*key)
    directory = root/"models"/bag/alg
    return directory/(run+suffix), directory/(run+".receipt")


def prepared(root):
    data = verify(root, "prepared")
    files = hashes()
    check(all(files[k] == v for k, v in data["source"].items()), "generation source changed")
    check(all(version(k) == v for k, v in data["versions"].items()), "environment changed")
    input_lock(root)
    return data


def inputs(root, data, bag):
    check(bag in BAGS, "invalid package")
    task, b = bag.split("-")
    tv = []
    for split, count_ in (("train", 2048), ("valid", 512)):
        name = bag+"-"+split
        graphs, y = fetch(root/"bags"/(name+".json"), data["tasks"][task]["files"][name])
        want = count_ if b == "8" else count_//16
        check(len(graphs) == len(y) == 2*sum(y) == want
              and all(type(v) is int and v in (0, 1) for v in y), "bag sizes")
        tv.append((graphs, y))
    return tv


def configure(root, commit, data):
    global BASE, HEAD, DATA, ALLOW
    BASE, HEAD, DATA, ALLOW = root, commit, data, set()
    conf("cpu")
    torch.set_num_interop_threads(1)
    # 训练进程只允许读取自己分到的两份输入，以及自己的模型目录。
    def guard(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        path = Path(os.path.realpath(os.fsdecode(args[0])))
        if path.is_relative_to(BASE) and path.parts[len(BASE.parts):len(BASE.parts)+1] in (
                ("blind",), ("bags",), ("models",)):
            if not any(path.is_relative_to(p) for p in ALLOW):
                raise PermissionError("package isolation")
    sys.addaudithook(guard)


@lru_cache(maxsize=1)
def banks(bag):
    training, validation = inputs(BASE, DATA, bag)
    train = Bank(*training, "cpu")
    return train, train.fixed(), Bank(*validation, "cpu").fixed()


def do_fit(item):
    key, pick = item
    bag, alg, run = key
    start, _ = lookup(*key)
    path, receipt = paths(BASE, key)
    ALLOW.clear()
    ALLOW.update([path.parent, BASE/"bags"/(bag+"-train.json"), BASE/"bags"/(bag+"-valid.json")])
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    check(not path.exists() and not receipt.exists(), "no overwrite")
    claim = path.with_suffix(".claim")
    record(claim, dict(key=key, commit=HEAD, seed=start, grid=pick, begin=time.time_ns()))
    if alg in CLASSIC:
        with redirect_stdout(io.StringIO()):
            row = classic(alg, inputs(BASE, DATA, bag), start, path)
    else:
        budget = schedule(int(bag.split("-")[1]))
        row = fit_one(alg, pick, start, *banks(bag), path, budget)
    stamp = record(receipt, dict(key=key, commit=HEAD, claim=filehash(claim), result=row))
    if alg in CLASSIC:
        gc.collect()
    return key, stamp


def checked(root, version_, key):
    path, report = paths(root, key)
    claim = path.with_suffix(".claim")
    data = fetch(report)
    row = data["result"]
    identity = fetch(claim, data["claim"])
    check(data["commit"] == identity["commit"] == version_ and tuple(data["key"]) == key
          and tuple(identity["key"]) == key and row["model_sha"] == filehash(path)
          and lookup(*key)[0] == identity["seed"] == row["seed"], "model identity")
    if key[1] in NEURAL:
        check(row["curve_sha"] == filehash(path.with_suffix(".json")) and
              identity["grid"] == row["grid"], "grid or trace")
    return row


def choices(root, version_):
    results = {}
    for bag in BAGS:
        results[bag] = {}
        for alg in NEURAL:
            rows = [checked(root, version_, (bag, alg, f"s{g}")) for g in range(len(GRID))]
            results[bag][alg] = choose(rows)
    return results


def ensure_space(root):
    free = shutil.disk_usage(root).free
    ram = int(next(x for x in Path("/proc/meminfo").read_text().splitlines()
                   if x.startswith("MemAvailable:")).split()[1])*1024
    check(free > 8*2**30 and ram > 20*2**30, "storage or RAM reserve")


def phase(root, head, data, name, workers, resume):
    first = name == "screen"
    queue = list(candidates() if first else confirmations())
    check(len(queue) == len(set(queue)) == (1872 if first else 504), "job count")
    selected = None if first else verify(root, "screen")["choices"]
    if not first:
        check(selected == choices(root, head), "choice changed")
    todo = []
    for key in queue:
        path, receipt = paths(root, key)
        bag, alg, run = key
        grid = None if alg in CLASSIC else int(run[1:]) if first else selected[bag][alg]
        if receipt.exists():
            check(resume, "already trained")
            checked(root, head, key)
        else:
            check(not path.exists() and not path.with_suffix(".claim").exists(),
                  "partial training, inspect manually")
            todo.append((key, grid))
    print(name, "pending", len(todo), "workers", workers, flush=True)
    with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                             initializer=configure, initargs=(root, head, data)) as pool:
        futures = [pool.submit(do_fit, item) for item in todo]
        try:
            for i, future in enumerate(as_completed(futures), 1):
                key, code = future.result()
                if i % 10 == 0 or i == len(todo) or i == 1:
                    ensure_space(root)
                    print(name, i, "of", len(todo), *key, code[:10], flush=True)
        except BaseException:
            for future in futures:
                future.cancel()
            raise
    order = {"/".join(k): filehash(paths(root, k)[1]) for k in queue}
    if first:
        selected = choices(root, head)
    input_lock(root)
    seal(root, name, dict(commit=head, receipts=order, choices=selected))
    print(name, "complete", len(queue), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["run"])
    parser.add_argument("--workers", type=int, required=True, choices=range(1, 33))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root, head = checkin()
    with (root/"fit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ensure_space(root)
        data = prepared(root)
        reg = dict(commit=head, input_sha=filehash(root/"prepared.json"), source=hashes(),
                   device="cpu", teacher=None, plan="05f", grid=GRID)
        if args.resume:
            check(verify(root, "registered") == dict(reg, grid=[list(g) for g in GRID]),
                  "registration changed")
        else:
            seal(root, "registered", reg)
        for stage in ("screen", "confirm"):
            if (root/(stage+".json")).exists():
                check(args.resume and verify(root, stage)["commit"] == head, "already finished")
                continue
            phase(root, head, data, stage, args.workers, args.resume)


if __name__ == "__main__":
    main()
