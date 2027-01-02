"""留出图和配对表分阶段放行。每个模型单独锁定，不覆盖已完成的前向。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import fcntl
import multiprocessing as mp
import pickle
import time

import numpy as np
import torch

from jointcount.blind import isolated
from jointcount.classical import infer
from jointcount.fit import choose
from synrace.common import read
from synrace.neural import Bank, conf, predict
from synrace.train import restore
from .design import (ALL, BATCHES, CLASSIC, NEURAL, check, fetch, filehash, jobs, locate,
                     locked, read_bag, record, seal, sources, uid, validate_origin, verify, where)
from .fit import audit, provenance


def constraints(rows):
    check(set(rows) == set(map(str, BATCHES)), "batches")
    out = {}
    for a in ALL:
        items = [rows[str(b)][a] for b in BATCHES]
        if a in NEURAL:
            cs = [c for r in items for c in r["confirm"]]
            low = sum(100*c["train"] <= 52*128 for c in cs)
            late = sum(c["reason"] == "limit" and c["best_tick"] >= 46 for c in cs)
            check(len(cs) == 128, "repeat count")
            out[a] = dict(total=128, low=low, late=late, limited=2*max(low, late) >= 128)
        else:
            n = sum(i["limited"] for i in items)
            out[a] = dict(total=64, edges=n, limited=n >= 32)
    return out


def freeze(root, head):
    meta = validate_origin(root, "prepared")
    reg = validate_origin(root, "registered")
    locked(root)
    fit = reg["commit"]
    screen, confirm = [verify(root, n) for n in ("screen", "confirm")]
    check(screen["choices"] == confirm["choices"] and screen["commit"] == confirm["commit"] == fit
          and len(list((root/"models").glob("*/*/*.receipt"))) == 4096
          and screen["receipts"] == provenance(root, "screen")
          and confirm["receipts"] == provenance(root, "confirm"), "fit stages")
    records = {}
    for b in BATCHES:
        read_bag(root, meta, b)
        items = {a: audit(root, fit, (b, a, "fixed"), None) for a in CLASSIC}
        for a in NEURAL:
            s = [audit(root, fit, (b, a, f"s{i}"), i) for i in range(8)]
            ix = choose(s)
            check(ix == screen["choices"][str(b)][a], "grid")
            c = [audit(root, fit, (b, a, f"c{i}"), ix) for i in range(2)]
            items[a] = dict(chosen=ix, screen=s, confirm=c)
        records[str(b)] = items
    locked(root)
    seal(root, "frozen", dict(commit=head, fit=fit, source=sources(), records=records,
         constraints=constraints(records), predictions=1024, fits=3840, classic_grids=13952,
         chain={s: filehash(root/(s+".json")) for s in ("prepared", "registered", "screen", "confirm")}))
    print("frozen 4096 receipts / 1024 predictors", flush=True)


def keys(b):
    return [(b, a, r) for a in ALL for r in (("c0", "c1") if a in NEURAL else ("fixed",))]


def entry(frozen, key):
    b, a, r = key
    row = frozen["records"][str(b)][a]
    return row["confirm"][int(r[1:])] if a in NEURAL else row


def destination(root, key):
    return root/"predictions"/(uid(key).replace("/", "-")+".json")


def read_prediction(root, frozen, stamp, key, sha=None):
    p = destination(root, key)
    claim = fetch(p.with_suffix(".claim"))
    check(claim == dict(key=uid(key), weights=entry(frozen, key)["model_sha"], frozen=stamp,
                        begin=claim["begin"]), "inference provenance")
    rec = fetch(p, sha)
    out = rec["output"]
    check(rec == dict(**claim, end=rec["end"], output=out) and rec["end"] >= claim["begin"]
          and len(out) == 512 and all(type(z) is int and z in (0, 1) for z in out),
          "prediction or timestamp")
    return out


def setup(root, meta, frozen, stamp):
    global BASE, META, FROZEN, STAMP
    BASE, META, FROZEN, STAMP = root, meta, frozen, stamp
    conf("cpu")
    torch.set_num_interop_threads(1)


def load_blind(root, meta, b, kind):
    check(kind in ("graphs", "key"), "unknown input")
    path = root/"blind"/f"{b}-{kind}.json"
    with isolated(path, meta["batches"][str(b)]["files"][kind]) as data:
        check(len(data) == 512 and (sorted(data) == list(range(512)) if kind == "key" else
                                   all(set(x) == {"x", "edges"} for x in data)), "blind schema")
        return data


def predict_batch(batch):
    b, todo = batch
    graphs = load_blind(BASE, META, b, "graphs")
    batches = Bank(graphs, None, "cpu").fixed()
    saved = {}
    for key in todo:
        check(key[0] == b, "wrong batch")
        a = key[1]
        row, path = entry(FROZEN, key), where(BASE, key)
        p = destination(BASE, key)
        check(not p.exists(), "no repeated prediction")
        model = (restore(path, row, a, "cpu") if a in NEURAL
                 else pickle.loads(read(path, row["model_sha"])))
        claim = dict(key=uid(key), weights=row["model_sha"], frozen=STAMP, begin=time.time_ns())
        record(p.with_suffix(".claim"), claim)
        y = (predict(model, batches).argmax(1).tolist() if a in NEURAL
             else infer(a, model, graphs).tolist())
        check(len(y) == 512 and set(y) <= {0, 1}, "predictions")
        saved[uid(key)] = record(p, dict(**claim, end=time.time_ns(), output=y))
    return saved


def release(root, head, workers, resume):
    locked(root)
    meta = validate_origin(root, "prepared")
    frozen = verify(root, "frozen")
    stamp = filehash(root/"frozen.json")
    check(frozen["commit"] == head and frozen["source"] == sources()
          and frozen["chain"]["prepared"] == filehash(root/"prepared.json")
          and not any((root/(s+".json")).exists() for s in ("predicted", "scored")),
          "release boundary")
    plan = dict(commit=head, frozen=stamp, models=1024, blind=filehash(root/"prepared.json"))
    folder = root/"predictions"
    if resume:
        check(verify(root, "release") == plan and folder.is_dir(), "wrong release")
    else:
        folder.mkdir(mode=0o700)
        seal(root, "release", plan)
    saved, work = {}, []
    for b in BATCHES:
        todo = []
        for k in keys(b):
            p = destination(root, k)
            if p.exists():
                check(resume, "existing output")
                read_prediction(root, frozen, stamp, k)
                saved[uid(k)] = filehash(p)
            else:
                check(not p.with_suffix(".claim").exists(), "partial prediction, inspect")
                todo.append(k)
        if todo:
            work.append((b, todo))
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("fork"), initializer=setup,
                             initargs=(root, meta, frozen, stamp)) as pool:
        pending = [pool.submit(predict_batch, task) for task in work]
        for f in as_completed(pending):
            saved.update(f.result())
            if len(saved) % 128 == 0:
                print("prediction", len(saved), flush=True)
    locked(root)
    check(set(saved) == {uid(k) for k in jobs("predict")} and len(saved) == 1024
          and len(list(folder.glob("*.json"))) == len(list(folder.glob("*.claim"))) == 1024,
          "prediction count")
    for k in jobs("predict"):
        read_prediction(root, frozen, stamp, k, saved[uid(k)])
    seal(root, "predicted", dict(**plan, sha256=saved, locked=True, samples=524288))
    print("predicted 1024, pairing keys still locked", flush=True)


def counts(outputs, perm, a):
    check(len(outputs) == 512 and sorted(perm) == list(range(512)), "paired cardinality")
    pairs = np.asarray(outputs)[perm].reshape(256, 2)
    if a in ("svm", "tree"):
        check((pairs[:, 0] == pairs[:, 1]).all(), "single-channel control split a pair")
    hits = (pairs == np.array([1, 0])).sum(axis=1)
    direct = [int(outputs[perm[i]] == 1)+int(outputs[perm[i+1]] == 0) for i in range(0, 512, 2)]
    check(hits.tolist() == direct, "pair count")
    return "".join(map(str, direct))


def score(root, head):
    locked(root)
    meta = validate_origin(root, "prepared")
    stamp = filehash(root/"frozen.json")
    f, p = verify(root, "frozen"), verify(root, "predicted")
    check(head == f["commit"] == p["commit"] and p["frozen"] == stamp and p["locked"]
          and p["blind"] == filehash(root/"prepared.json") and len(p["sha256"]) == 1024
          and not (root/"scored.json").exists(), "one score after lock")
    # 放行顺序表前一次检查完所有批次和全部模型，保持文件中的原始乱序。
    raw = {k: read_prediction(root, f, stamp, k, p["sha256"][uid(k)]) for k in jobs("predict")}
    result = {}
    for b in BATCHES:
        perm = load_blind(root, meta, b, "key")
        for k in keys(b):
            result[uid(k)] = counts(raw[k], perm, k[1])
    locked(root)
    seal(root, "scored", dict(commit=head, prediction_sha=filehash(root/"predicted.json"),
                              counts=result, locked=True))
    print("scored", len(result))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("freeze", "predict", "score"))
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--workers", type=int, choices=range(1, 17), default=8)
    args = parser.parse_args()
    root, head = locate()
    with (root/"evaluate.lock").open("a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "predict":
            release(root, head, args.workers, args.resume)
        elif args.action == "freeze":
            check(not args.resume and not (root/"frozen.json").exists(), "already frozen")
            freeze(root, head)
        else:
            check(not args.resume, "no rescoring")
            score(root, head)


if __name__ == "__main__":
    main()
