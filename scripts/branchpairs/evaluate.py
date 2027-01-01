"""D4 分阶段解封，仅在五百九十四份拟合凭据和验证重载核对后评分。"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import multiprocessing as mp
import pickle
import time

import numpy as np
import torch

from jointcount.blind import correct, isolated
from jointcount.freeze import trace
from jointcount.spec import seal, verify
from synrace.common import (NEURAL, check, count, fetch, filehash, read, record)
from synrace.neural import Bank, conf, predict
from synrace.train import restore
from .classical import apply, detail
from .fit import choices, inputs, path, provenance, receipt
from .spec import ALL, BAGS, CLASSIC, HELD, checked_root, identifier, lock, seed, source, tasks


def selected_keys():
    return [(b, a, "fixed") for b in BAGS for a in CLASSIC]+list(tasks("confirm"))


def bind(root, fit_head, b, a, r, grid):
    key = b, a, r
    row = receipt(root, fit_head, key)
    if a in CLASSIC:
        return detail(a, row, seed(b, r), b)
    curve = fetch(path(root, key).with_suffix(".json"), row["curve_sha"])
    trace(row, curve, "D4", b, grid, seed(b, r))
    return row


def limitations(records):
    flags = {}
    for size, bags in (("small", range(8)), ("full", (8,))):
        meta = {}
        for alg in ALL:
            rows = [records[f"D4-{b}"][alg] for b in bags]
            if alg in NEURAL:
                entries = [(r["t_size"], c) for r in rows for c in r["confirm"]]
                low = sum(int(c["train"]*100 <= n*52) for n, c in entries)
                late = sum(int(c["reason"] == "limit" and c["best_tick"] >=
                               (46 if size == "small" else 77)) for _, c in entries)
                meta[alg] = dict(selected=[r["chosen"] for r in rows], total=len(entries),
                                 low_train=low, late=late, limited=2*max(low, late) >= len(entries))
            else:
                n = sum(r["limited"] for r in rows)
                meta[alg] = dict(selected=[r["chosen"] for r in rows], packages=len(rows),
                                 limited_count=n, limited=2*n >= len(rows))
        flags["D4/"+size] = meta
    return flags


def freeze(root, head):
    data = provenance(root)
    fit = verify(root, "registered")["commit"]
    picked = choices(root, fit)
    for name in ("screen", "confirm"):
        expected = {identifier(*k): filehash(path(root, k).with_suffix(".receipt"))
                    for k in tasks(name)}
        check(verify(root, name) == dict(commit=fit, choices=picked, receipts=expected),
              "fit stage mismatch")
    records = {}
    for b in BAGS:
        n, v = [len(x) for x, y in inputs(root, data, b)]
        group = {a: bind(root, fit, b, a, "fixed", None) for a in CLASSIC}
        for a in NEURAL:
            selected = picked[str(b)][a]
            screen = [bind(root, fit, b, a, f"s{j}", j) for j in range(8)]
            confirm = [bind(root, fit, b, a, f"c{j}", selected) for j in range(count(b))]
            check(a not in ("sage", "gat") or selected >= 4, "constant-channel grid")
            group[a] = dict(t_size=n, v_size=v, screen=screen, confirm=confirm, chosen=selected)
        records[f"D4-{b}"] = group
    check(len(list((root/"models").glob("*/*/*.receipt"))) == 594, "extra or missing fit")
    lock(root)
    result = dict(commit=head, fit=fit, fits=558, predictions=162, classic_grids=2340,
                  input=filehash(root/"prepared.json"), source=source(),
                  screened=filehash(root/"screen.json"), confirmed=filehash(root/"confirm.json"),
                  constraints=limitations(records), records=records)
    seal(root, "frozen", result)
    print("frozen", len(records), 558, 162)


def entry(frozen, key):
    b, a, r = key
    cell = frozen["records"][f"D4-{b}"][a]
    return cell["confirm"][int(r[1:])] if a in NEURAL else cell


def get_inputs(root, data, suffix):
    out = {}
    for name in HELD:
        label = name+"-"+suffix
        with isolated(root/"blind"/(label+".json"), data["task"]["files"][label]) as arr:
            check(len(arr) == 512 and (sorted(arr) == list(range(512)) if suffix == "key"
                                      else all(set(g) == {"x", "edges"} for g in arr)), "schema")
            out[name] = arr
    lock(root)
    return out


def dest(root, key):
    return root/"predictions"/(identifier(*key).replace("/", "-")+".json")


def setup(root, stamp, frozen, samples):
    global ROOT, STAMP, FROZEN, SAMPLES, BLOCKS, CACHE
    conf("cpu")
    torch.set_num_interop_threads(1)
    ROOT, STAMP, FROZEN, SAMPLES = root, stamp, frozen, samples
    BLOCKS, CACHE = {}, {k: {} for k in HELD}


def infer(key):
    b, alg, r = key
    model_path = path(ROOT, key)
    row = entry(FROZEN, key)
    model = (restore(model_path, row, alg, "cpu") if alg in NEURAL else
             pickle.loads(read(model_path, row["model_sha"])))
    fp = dest(ROOT, key)
    claim = dict(key=identifier(*key), frozen=STAMP, weights=row["model_sha"], start=time.time_ns())
    check(not fp.exists(), "prediction exists")
    record(fp.with_suffix(".claim"), claim)
    outputs = {}
    for split, graphs in SAMPLES.items():
        if alg in NEURAL:
            if split not in BLOCKS:
                BLOCKS[split] = Bank(graphs, None, "cpu").fixed()
            pred = predict(model, BLOCKS[split]).argmax(1).tolist()
        else:
            pred = apply(alg, model, graphs, CACHE[split]).tolist()
        check(len(pred) == 512 and set(pred) <= {0, 1}, "invalid prediction")
        outputs[split] = pred
    return identifier(*key), record(fp, dict(**claim, end=time.time_ns(), outputs=outputs))


def confirmed(root, frozen, stamp, key, checksum):
    fp = dest(root, key)
    item = fetch(fp, checksum)
    claim = fetch(fp.with_suffix(".claim"))
    check(claim == dict(key=identifier(*key), weights=entry(frozen, key)["model_sha"],
                        frozen=stamp, start=item["start"])
          and all(item[k] == v for k, v in claim.items()) and item["end"] > claim["start"]
          and set(item["outputs"]) == set(HELD)
          and all(len(z) == 512 and set(z) <= {0, 1} for z in item["outputs"].values()),
          "unverified prediction")
    return item["outputs"]


def release(root, head, workers, resume):
    data = provenance(root)
    check(not (root/"predicted.json").exists() and not (root/"scored.json").exists(),
          "cannot repeat predictions")
    frozen = verify(root, "frozen")
    stamp = filehash(root/"frozen.json")
    keys = selected_keys()
    check(len(set(keys)) == len(keys) == 162 and frozen["commit"] == head
          and frozen["source"] == source() and frozen["fit"] == verify(root, "registered")["commit"]
          and frozen["input"] == filehash(root/"prepared.json") and all(
              filehash(path(root, k)) == entry(frozen, k)["model_sha"] for k in keys), "freeze")
    state = dict(commit=head, frozen=stamp, blind=frozen["input"], models=162)
    if resume:
        check(verify(root, "release") == state, "resume mismatch")
    else:
        (root/"predictions").mkdir(mode=0o700)
        seal(root, "release", state)
    todo, rows = [], {}
    for key in keys:
        fp = dest(root, key)
        if fp.exists():
            check(resume, "repeated prediction")
            rows[identifier(*key)] = filehash(fp)
            confirmed(root, frozen, stamp, key, filehash(fp))
        else:
            check(not fp.with_suffix(".claim").exists(), "partial prediction, inspect")
            todo.append(key)
    if todo:
        graphs = get_inputs(root, data, "graphs")
        with ProcessPoolExecutor(max_workers=workers, mp_context=mp.get_context("fork"),
                                 initializer=setup, initargs=(root, stamp, frozen, graphs)) as pool:
            futures = [pool.submit(infer, k) for k in todo]
            for j, job in enumerate(as_completed(futures), 1):
                label, sha = job.result()
                rows[label] = sha
                if j % 20 == 0 or j == len(todo):
                    print("predicted", j, "of", len(todo), flush=True)
    check(len(rows) == len(list((root/"predictions").glob("*.json"))) ==
          len(list((root/"predictions").glob("*.claim"))) == 162, "coverage")
    for k in keys:
        confirmed(root, frozen, stamp, k, rows[identifier(*k)])
    lock(root)
    seal(root, "predicted", dict(**state, sha256=rows, samples=162*512*3,
                                 locked=True, done=time.time_ns()))
    print("all predictions sealed")


def score(root, head):
    lock(root)
    check(not (root/"scored.json").exists(), "already scored")
    pred = verify(root, "predicted")
    data, frozen = verify(root, "prepared"), verify(root, "frozen")
    stamp = filehash(root/"frozen.json")
    check(pred["commit"] == head and pred["frozen"] == stamp and pred["locked"]
          and pred["blind"] == filehash(root/"prepared.json")
          and len(pred["sha256"]) == 162, "prediction provenance")
    answers = {k: confirmed(root, frozen, stamp, k, pred["sha256"][identifier(*k)])
               for k in selected_keys()}
    perm = get_inputs(root, data, "key")
    raw = {}
    for k, outputs in answers.items():
        tag = identifier(*k)
        raw[tag] = {}
        for split in HELD:
            if k[1] in ("svm", "tree"):
                check(np.all(np.ptp(np.asarray(outputs[split])[perm[split]].reshape(-1, 2),
                                    axis=1) == 0), "negative control separated a pair")
            raw[tag][split] = correct(outputs[split], perm[split])
    lock(root)
    seal(root, "scored", dict(commit=head, prediction_sha=filehash(root/"predicted.json"),
                              indicators=raw, locked=True))
    print("scored", len(raw))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "predict", "score"))
    parser.add_argument("--workers", choices=range(1, 17), type=int, default=8)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root, head = checked_root()
    with (root/"evaluate.lock").open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "predict":
            release(root, head, args.workers, args.resume)
        elif args.action == "freeze":
            check(not args.resume and not (root/"frozen.json").exists(), "already frozen")
            freeze(root, head)
        else:
            check(not args.resume, "cannot rescore")
            score(root, head)


if __name__ == "__main__":
    main()
