"""不加载网络，依据冻结表独立检查筛选、步数、重载及训练文件。"""
from itertools import product
import math

import numpy as np

from .common import (GRID, CS, TASKS, NEURAL, TRAD, check, digest, eligible, fetch,
                     filehash, private)


def training_order(size, seed, epochs):
    rng = np.random.default_rng(seed)
    return digest("".join(digest(rng.permutation(size).astype("<i8").tobytes())
                          for _ in range(epochs)).encode())


def check_state(path, sha):
    private(path, 0o400)
    check(filehash(path) == sha, "weight integrity")


def validate_neural(task, bag, alg, d, directory, demo=None):
    size, freq, max_ticks = (64, 64, 80) if bag == 8 else (32, 24, 48)
    nt, nv = (2048, 512) if bag == 8 else (128, 32)
    if demo:
        nt, nv, (size, freq, max_ticks) = demo
    seed = 550100 + 1000*TASKS.index(task) + 10*bag
    check(d["alg"] == alg in NEURAL and d["v_size"] == nv and d["t_size"] == nt and
          tuple(d["budget"]) == (size, freq, max_ticks), "budget")
    check(len(d["screen"]) == 8 and len(d["confirm"]) == (5 if bag == 8 else 2), "runs")
    trials = d["screen"]
    valid = [j for j in range(8) if eligible(task, alg, j)]
    selected = min(valid, key=lambda k: (-trials[k]["valid"], trials[k]["loss"], k))
    check(selected == d["chosen"], "validation selection")
    for index, m in enumerate(trials + d["confirm"]):
        search = index < 8
        k = index if search else selected
        stem = "s"+str(k) if search else "c"+str(index-8)
        check(m["grid"] == k and m["seed"] == seed+(0 if search else index-7), "fit seed")
        check(m["parameters"] > 0 and m["avg"] > 0 and math.isfinite(m["train_loss"])
              and m["avg"] == trials[0]["avg"] and 0 <= m["train"] <= nt, "training stats")
        curve = fetch(directory/(stem+".json"), m["curve_sha"])
        check_state(directory/(stem+".pt"), m["model_sha"])
        check(len(curve) == m["ticks"] and 0 < len(curve) <= max_ticks
              and m["updates"] == freq*len(curve), "curve")
        check(m["shuffle_sha"] == training_order(nt, m["seed"], m["updates"]*size//nt),
              "matching shuffle")
        best = min(range(len(curve)), key=lambda j: (-curve[j]["correct"], curve[j]["loss"], j))
        check((best+1, curve[best]["correct"], curve[best]["loss"]) ==
              (m["best_tick"], m["valid"], m["loss"]), "selected step")
        rate = .003 if k % 2 == 0 else .001
        last = 0
        for j, row in enumerate(curve, start=1):
            check(0 <= row["correct"] <= nv and min(row.values()) >= 0 and
                  all(math.isfinite(v) for v in row.values()) and row["rate"] == rate,
                  "learning rate or numbers")
            if row["correct"] == nv and row["loss"] < .001:
                check(0 <= row["train_check"] <= nt, "saturation check")
                if row["train_check"] == nt:
                    check(j == len(curve) and m["reason"] == "saturated", "late saturation")
            prev = curve[:j-1]
            if not prev or row["correct"] > max(p["correct"] for p in prev) or (
                    row["loss"] < min(p["loss"] for p in prev)):
                last = j
            check(j-last < 15 or j == len(curve), "late stopping")
            if j-last in (6, 12):
                rate /= 2
        if m["reason"] == "saturated":
            check(curve[-1]["correct"] == nv and curve[-1]["loss"] < .001 and
                  curve[-1]["train_check"] == nt, "saturation")
        elif m["reason"] == "limit":
            check(len(curve) == max_ticks and len(curve)-last < 15, "limit")
        else:
            check(m["reason"] == "patience" and len(curve)-last == 15, "early stop")
    return len(trials) + len(d["confirm"])


def validate_classic(task, bag, data, directory, demo=None):
    nt, nv = (2048, 512) if bag == 8 else (128, 32)
    if demo:
        nt, nv = demo[:2]
    check(set(data) == set(TRAD), "classic methods")
    for kind, d in data.items():
        check(d["t_size"] == nt and d["v_size"] == nv and d["reload_ok"] and
              0 <= d["train"] <= nt and
              d["seed"] == 550100 + 1000*TASKS.index(task)+10*bag, "classic run")
        check_state(directory/(kind+".pkl"), d["model_sha"])
        grid = d["grid"]
        check(all(0 <= r["valid"] <= nv for r in grid), "classic accuracy")
        if kind == "tree":
            check([(c["h"], c["leaves"], c["minleaf"]) for c in grid] ==
                  list(product((1, 3), (7, 31), (4, 12))), "tree grid")
            for c in grid:
                trace = c["trace"]
                check(len(trace) == c["ticks"] and 0 < len(trace) <= 400, "tree epochs")
                current = 0
                for i, (correct, loss) in enumerate(trace):
                    check(0 <= correct <= nv and math.isfinite(loss), "tree numbers")
                    if (-correct, loss) < (-trace[current][0], trace[current][1]):
                        current = i
                    check(i-current < 45 or i+1 == len(trace), "tree late")
                check(len(trace) == min(400, current+46) and c["best_tick"] == current+1 and
                      tuple(trace[current]) == (c["valid"], c["loss"]), "tree selection")
            winner = min(range(8), key=lambda i: (-grid[i]["valid"], grid[i]["loss"], i))
            limited = grid[winner]["ticks"] == 400 and grid[winner]["best_tick"] >= 381
        else:
            if kind == "wl":
                got = [(c["degree"], c["h"], c["cosine"], c["C"]) for c in grid]
                want = product((False, True), range(1, 5), (False, True), CS)
            else:
                got = [(c["h"], c["gamma"], c["C"]) for c in grid]
                want = product((1, 3), (None, 1/16, 1., 16.), CS)
            check(got == list(want) and all(c["iters"] > 0 for c in grid), "SVM grid")
            winner = max(range(len(grid)), key=lambda i: grid[i]["valid"])
            endpoint = grid[winner]["C"] in (CS[0], CS[-1])
            check(endpoint == d["boundary"], "SVM bound")
            near = winner + (1 if grid[winner]["C"] == CS[0] else -1)
            limited = endpoint and grid[near]["valid"] < grid[winner]["valid"]
        check(winner == d["chosen"] and d["valid"] == grid[winner]["valid"] and
              d["limited"] == limited, "classic winner")
    return sum(len(d["grid"]) for d in data.values())
