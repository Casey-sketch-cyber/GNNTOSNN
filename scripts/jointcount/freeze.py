"""在开启任何评估输入前，独立检查拟合凭据、打乱、选轮、早停和限制标记。"""
from __future__ import annotations

from functools import lru_cache
import math
import sys

import numpy as np

from synrace.common import (CS, NEURAL, check, count, digest, encode, fetch, filehash,
                            private, schedule)
from .fit import candidates, checked, confirmations, inputs, paths, prepared
from .spec import (ALL, BAGS, CLASSIC, TASKS, checkin, hashes, input_lock, seal, seed,
                   verify)


@lru_cache(None)
def shuffles(start, size, steps, interval, batch):
    rng = np.random.default_rng(start)
    stream = []
    for _ in range(steps*interval*batch//size):
        order = rng.permutation(size).astype("<i8").tobytes()
        stream.append(digest(order))
    return digest("".join(stream).encode())


def trace(row, curve, task, b, index, start):
    batch, stride, limit = schedule(b)
    n, v = (2048, 512) if b == 8 else (128, 32)
    check(row["seed"] == start and row["grid"] == index and row["parameters"] > 0
          and len(curve) == row["ticks"] <= limit and 0 <= row["train"] <= n
          and row["updates"] == stride*len(curve) and row["reload_error"] >= 0
          and (row["shuffle_sha"] == shuffles(start, n, len(curve), stride, batch)),
          "neural identifiers")
    peak, low, stale = -1, float("inf"), 0
    rate = .003 if index % 2 == 0 else .001
    for tick, data in enumerate(curve, 1):
        good, loss = data["correct"], data["loss"]
        check(data["rate"] == rate and 0 <= good <= v and loss >= 0
              and all(math.isfinite(x) for x in data.values()), "learning curve")
        stale = stale+1 if good <= peak and loss >= low else 0
        peak, low = max(good, peak), min(loss, low)
        saturated = good == v and loss < .001 and data["train_check"] == n
        if saturated or stale >= 15 or tick == limit:
            expected = "saturated" if saturated else "patience" if stale >= 15 else "limit"
            check(tick == len(curve) and expected == row["reason"], "stopping reason")
            break
        if stale in (6, 12):
            rate /= 2
    else:
        raise ValueError(f"{task} stopped early")
    best = sorted(range(len(curve)), key=lambda i: (-curve[i]["correct"], curve[i]["loss"], i))[0]
    check(row["best_tick"] == best+1 and row["valid"] == curve[best]["correct"]
          and row["loss"] == curve[best]["loss"], "checkpoint mismatch")


def classic_summary(alg, row, start, b):
    n, v = (2048, 512) if b == 8 else (128, 32)
    grid = row["grid"]
    check(len(grid) == dict(wl=112, svm=56, tree=8, joint=42)[alg] and
          row["seed"] == start and row["t_size"] == n and row["v_size"] == v and
          row["reload_ok"] and all(0 <= r["valid"] <= v for r in grid), "classic grid")
    ix = min(range(len(grid)), key=lambda i: (-grid[i]["valid"], grid[i].get("loss", 0), i))
    check(row["chosen"] == ix and grid[ix]["valid"] == row["valid"], "selected grid")
    if alg in ("svm", "tree"):
        check(2*row["train"] == n and all(2*k["valid"] == v for k in grid), "control mismatch")
    if alg == "tree":
        limited = grid[ix]["best_tick"] >= 381 and grid[ix]["ticks"] == 400
    else:
        check([r["C"] for r in grid] == list(CS)*(len(grid)//len(CS)), "C values")
        end = grid[ix]["C"]
        boundary = end in (CS[0], CS[-1])
        check(boundary == row["boundary"], "C boundary")
        limited = boundary and grid[ix+(1 if end == CS[0] else -1)]["valid"] < row["valid"]
    check(row["limited"] == limited, "restriction flag")
    return {**row, "grid": [{k: v for k, v in z.items() if k != "trace"} for z in grid]}


def flags(records):
    results = {}
    for t in TASKS:
        for size, bags in (("small", range(8)), ("full", [8])):
            item = {}
            for a in ALL:
                rows = [records[f"{t}-{b}"][a] for b in bags]
                selected = [r["chosen"] for r in rows]
                if a in NEURAL:
                    end = 46 if size == "small" else 77
                    entries = [(r["t_size"], c) for r in rows for c in r["confirm"]]
                    late = sum(c["reason"] == "limit" and c["best_tick"] >= end for _, c in entries)
                    low = sum(100*c["train"] <= 52*n for n, c in entries)
                    item[a] = dict(selected=selected, low_train=low, late=late, total=len(entries),
                                   limited=2*max(low, late) >= len(entries))
                else:
                    limited = sum(r["limited"] for r in rows)
                    item[a] = dict(selected=selected, packages=len(rows), limited_count=limited,
                                   limited=2*limited >= len(rows))
            results[f"{t}/{size}"] = item
    return results


def provenance(root):
    reg = verify(root, "registered")
    current = hashes()
    check(reg["input_sha"] == filehash(root/"prepared.json")
          and all(current[k] == h for k, h in reg["source"].items()), "fit provenance")
    return reg


def freeze(root, version):
    pre = prepared(root)
    reg = provenance(root)
    head = reg["commit"]
    screen, confirm = [verify(root, s) for s in ("screen", "confirm")]
    for stage, keys in ((screen, candidates()), (confirm, confirmations())):
        check(stage["commit"] == head and stage["receipts"] ==
              {"/".join(k): filehash(paths(root, k)[1]) for k in keys}, "not fully trained")
    check(confirm["choices"] == screen["choices"], "different plans")
    records = {}
    for bag in BAGS:
        task, code = bag.split("-")
        b = int(code)
        start = seed(task, b)
        t, v = [len(x) for x, y in inputs(root, pre, bag)]
        groups = {}
        for alg in CLASSIC:
            info = checked(root, head, (bag, alg, "fixed"))
            groups[alg] = classic_summary(alg, info, start, b)
        for alg in NEURAL:
            best = screen["choices"][bag][alg]
            base, final = [], []
            for suffix, amount in (("s", 8), ("c", count(b))):
                for i in range(amount):
                    key = (bag, alg, f"{suffix}{i}")
                    path = paths(root, key)[0]
                    r = checked(root, head, key)
                    curve = fetch(path.with_suffix(".json"), r["curve_sha"])
                    first = suffix == "s"
                    trace(r, curve, task, b, i if first else best, start if first else start+i+1)
                    (base if first else final).append(r)
            chosen = min((-r["valid"], r["loss"], r["grid"]) for r in base)[2]
            check(chosen == best, "not best on validation")
            groups[alg] = dict(t_size=t, v_size=v, screen=base, confirm=final, chosen=chosen)
        records[bag] = groups
    check(len(list((root/"models").glob("*/*/*.receipt"))) == 2376, "fit count")
    input_lock(root)
    stamp = dict(commit=version, fit=head, input=reg["input_sha"], source=hashes(),
                 fits=2232, classic_grids=36*(112+56+8+42), predictions=648,
                 screened=filehash(root/"screen.json"), confirmed=filehash(root/"confirm.json"),
                 constraints=flags(records), records=records)
    seal(root, "frozen", stamp)
    print("frozen", len(records), stamp["fits"], stamp["predictions"], flush=True)


if __name__ == "__main__":
    check(sys.argv[1:] == ["freeze"], "explicit freeze only")
    freeze(*checkin())
