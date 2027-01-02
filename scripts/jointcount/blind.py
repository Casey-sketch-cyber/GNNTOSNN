"""先锁定全部拟合，再只读无标签图进行单次预测，最后单独解封配对顺序计分。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import fcntl
from itertools import product
import multiprocessing as mp
import os
import pickle
import time

import numpy as np
import torch

from synrace.common import (NEURAL, check, count, digest, encode, fetch, filehash, private,
                            read, record)
from synrace.neural import Bank, conf, predict
from synrace.train import restore
from .classical import infer
from .features import joint, simple
from .fit import paths
from .freeze import provenance
from .spec import ALL, CLASSIC, HELD, TASKS, checkin, hashes, input_lock, seal, verify


@contextmanager
def isolated(path, sha):
    private(path, 0)
    try:
        path.chmod(0o400)
        data = fetch(path, sha)
    finally:
        path.chmod(0)
    private(path, 0)
    yield data


def keys(task):
    for b, alg in product(range(9), ALL):
        for i in range(count(b) if alg in NEURAL else 1):
            yield (f"{task}-{b}", alg, f"c{i}" if alg in NEURAL else "fixed")


def identity(frozen, key):
    bag, alg, run = key
    family = frozen["records"][bag][alg]
    return family["confirm"][int(run[1:])] if alg in NEURAL else family


def get_inputs(root, prepared, task, kind):
    parts = {}
    for split in HELD:
        name = f"{task}-{split}-{kind}"
        with isolated(root/"blind"/(name+".json"), prepared["tasks"][task]["files"][name]) as x:
            check(len(x) == 512, "wrong cardinality")
            if kind == "graphs":
                check(all(set(g) == {"x", "edges"} for g in x), "unexpected blind input")
            else:
                check(sorted(x) == list(range(512)), "not a permutation")
            parts[split] = x
    return parts


def prediction_file(root, key):
    return root/"predictions"/("-".join(key)+".json")


def setup(root, frozen, fingerprint, parts):
    global ROOT, FROZEN, STAMP, INPUTS, NEURAL_BATCHES, FEATURES
    ROOT, FROZEN, STAMP, INPUTS = root, frozen, fingerprint, parts
    conf("cpu")
    torch.set_num_interop_threads(1)
    FEATURES, NEURAL_BATCHES = {}, {}


def infer_one(key):
    bag, alg, run = key
    path = paths(ROOT, key)[0]
    entry = identity(FROZEN, key)
    dest = prediction_file(ROOT, key)
    if alg in NEURAL:
        model = restore(path, entry, alg, "cpu")
    else:
        model = pickle.loads(read(path, entry["model_sha"]))
    out = {}
    claim = dict(key=key, frozen=STAMP, weights=entry["model_sha"], start=time.time_ns())
    check(not dest.exists(), "already predicted")
    record(dest.with_suffix(".claim"), claim)
    for part, graphs in INPUTS.items():
        if alg in NEURAL:
            if part not in NEURAL_BATCHES:
                NEURAL_BATCHES[part] = Bank(graphs, None, "cpu").fixed()
            result = predict(model, NEURAL_BATCHES[part]).argmax(1).tolist()
        else:
            if alg == "wl":
                x = None
            else:
                make = joint if alg == "joint" else simple
                if (make, part) not in FEATURES:
                    FEATURES[make, part] = make(graphs)
                x = FEATURES[make, part]
            result = infer(alg, model, graphs, x).tolist()
        check(len(result) == 512 and set(result) <= {0, 1}, "bad predictions")
        out[part] = result
    sha = record(dest, dict(**claim, end=time.time_ns(), outputs=out))
    return "/".join(key), sha


def validate_predictions(root, frozen, stamp, key, checksum=None):
    path = prediction_file(root, key)
    data = fetch(path, checksum)
    check(fetch(path.with_suffix(".claim")) ==
          {k: data[k] for k in ("key", "weights", "frozen", "start")}, "claim mismatch")
    row = identity(frozen, key)
    check(tuple(data["key"]) == key and data["weights"] == row["model_sha"]
          and data["frozen"] == stamp and data["start"] < data["end"]
          and set(data["outputs"]) == set(HELD)
          and all(len(v) == 512 and set(v) <= {0, 1} for v in data["outputs"].values()),
          "prediction receipt")
    return data["outputs"]


def release(root, head, workers, resume):
    check(not (root/"predicted.json").exists() and not (root/"scored.json").exists(),
          "predictions sealed")
    input_lock(root)
    reg = provenance(root)
    pre, frozen = verify(root, "prepared"), verify(root, "frozen")
    stamp = filehash(root/"frozen.json")
    check(frozen["commit"] == head and frozen["fit"] == reg["commit"] and
          frozen["source"] == hashes() and frozen["input"] == reg["input_sha"], "frozen mismatch")
    planned = dict(commit=head, frozen=stamp, blind=reg["input_sha"], models=648)
    directory = root/"predictions"
    check(all(filehash(paths(root, k)[0]) == identity(frozen, k)["model_sha"]
              for t in TASKS for k in keys(t)), "weights changed")
    if resume:
        check(verify(root, "release") == planned, "release mismatch")
    else:
        directory.mkdir(mode=0o700)
        seal(root, "release", planned)
    reports = {}
    for task in TASKS:
        todo = []
        for key in keys(task):
            path = prediction_file(root, key)
            if path.exists():
                check(resume, "unexpected prediction")
                validate_predictions(root, frozen, stamp, key)
                reports["/".join(key)] = filehash(path)
            else:
                check(not path.with_suffix(".claim").exists(), "interrupted, never repeat")
                todo.append(key)
        if not todo:
            continue
        graphs = get_inputs(root, pre, task, "graphs")
        input_lock(root)
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                 initializer=setup, initargs=(root, frozen, stamp, graphs)) as pool:
            futures = [pool.submit(infer_one, key) for key in todo]
            for result in as_completed(futures):
                name, sha = result.result()
                reports[name] = sha
        print(task, "predicted", len(todo), flush=True)
    check(len(reports) == len(list(directory.glob("*.json"))) ==
          len(list(directory.glob("*.claim"))) == 648, "model coverage")
    for task in TASKS:
        for k in keys(task):
            validate_predictions(root, frozen, stamp, k, reports["/".join(k)])
    input_lock(root)
    seal(root, "predicted", dict(**planned, sha256=reports, samples=648*3*512,
                                 locked=True, done=time.time_ns()))
    print("all predictions frozen, labels still locked", flush=True)


def correct(predictions, permutation):
    truth = np.arange(512) % 2 == 0
    ordered = np.asarray(predictions)[permutation]
    bits = ordered == truth
    return np.packbits(bits, bitorder="little").tobytes().hex()


def score(root, head):
    input_lock(root)
    check(not (root/"scored.json").exists(), "already scored")
    pre, frozen = verify(root, "prepared"), verify(root, "frozen")
    stamp = filehash(root/"frozen.json")
    blind = verify(root, "predicted")
    check(blind["frozen"] == stamp and blind["commit"] == head and blind["locked"]
          and filehash(root/"prepared.json") == blind["blind"]
          and len(blind["sha256"]) == 648, "freeze first")
    # 验证全部预测后才解封顺序。每对按照正、负排列，模型从未获得这份顺序表。
    raw = {k: validate_predictions(root, frozen, stamp, k, blind["sha256"]["/".join(k)])
           for t in TASKS for k in keys(t)}
    results = {}
    for task in TASKS:
        perms = get_inputs(root, pre, task, "key")
        for key in keys(task):
            combos = {}
            for split in HELD:
                pred = raw[key][split]
                order = perms[split]
                combo = correct(pred, order)
                if key[1] in ("svm", "tree"):
                    check(np.all(np.ptp(np.asarray(pred)[order].reshape(-1, 2), axis=1) == 0),
                          "single-channel control separated a pair")
                combos[split] = combo
            results["/".join(key)] = combos
    input_lock(root)
    seal(root, "scored", dict(commit=head, prediction_sha=filehash(root/"predicted.json"),
                              indicators=results, locked=True))
    print("scored", len(results), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("predict", "score"))
    parser.add_argument("--workers", type=int, default=12, choices=range(1, 17))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root, head = checkin()
    with (root/"evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "predict":
            release(root, head, args.workers, args.resume)
        else:
            check(not args.resume, "score separately")
            score(root, head)


if __name__ == "__main__":
    main()
