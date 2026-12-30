"""用全人造正确指示预演两套评分，拒绝接触正式样本与运行目录。"""
from __future__ import annotations

import copy
from random import Random
import sys

from .common import (ALL, GROUPS, NEURAL, RIVALS, SPLITS, TASKS, TRAD, UNITS, allow_only,
                     check, count, date, label, private, record)
from .diagnose import diagnose
from .metrics import evaluate, holm
from .recheck import compare_report, indicators
from .recording import location, sources
from .score import mark, read_all
from .extra_test import extra_files, more_stats


def pretend_metadata():
    out = {}
    for t, b in GROUPS:
        n = 2048 if b == 8 else 128
        bag = out[label(t, b)] = {}
        for a in ALL:
            info = bag[a] = dict(t_size=n, v_size=n//4, chosen=0)
            if a in NEURAL:
                info["screen"] = [dict(valid=n//8, train=n//2, loss=.7, grid=i) for i in range(8)]
                if t.startswith("B") and a in ("sage", "gat"):
                    info["chosen"] = 4
                info["confirm"] = [dict(reason="patience", train=n, best_tick=10,
                                        grid=info["chosen"]) for _ in range(count(b))]
            elif a == "tree":
                info.update(grid=[dict(valid=12, loss=.6, ticks=100, best_tick=55)
                                  for _ in range(8)], limited=False)
            else:
                end = t == "M" and a == "wl" and b == 8
                info.update(boundary=True, limited=end, grid=[dict(valid=10) for _ in range(
                    112 if a == "wl" else 56)])
                info["grid"][0]["valid"] += int(end)
    out["B3-0"]["sage"]["screen"][3]["valid"] -= 1
    for i in range(4):
        for j in range(2):
            out[f"R-{i}"]["gcn"]["confirm"][j]["train"] = 63
    for j in range(3):
        out["R-8"]["gin0"]["confirm"][j].update(reason="limit", best_tick=77)
    return out


def pretend_predictions(out):
    orders, pred = {}, {"workers": {}}
    rng = Random(5991)
    for t in TASKS:
        for part in SPLITS:
            n = 128 if t.startswith("B") else 32
            ix = list(range(512))
            rng.shuffle(ix)
            orders[t, part] = [(str(j//n), ix[2*j], ix[2*j+1]) for j in range(256)]
    def make(t, part, alg, b, j):
        values = [0]*512
        for v, pos, neg in orders[t, part]:
            if t == "M":
                values[pos] = int(alg == "gin0")
            elif t == "R":
                if alg in NEURAL and j == 0:
                    values[pos], values[neg] = 1, 0
                else:
                    values[pos], values[neg] = 0, 1
            elif t == "B2":
                values[pos] = values[neg] = j % 2
            else:
                values[pos] = int(rng.random() < .54+.06*int(v)+b/80)
                values[neg] = int(rng.random() < .42-j/40)
        return values
    for t, b in GROUPS:
        tag = label(t, b)
        pred["workers"][tag] = {}
        for unit in UNITS:
            path = out/"pred"/tag/unit
            path.mkdir(mode=0o700, parents=True)
            methods = TRAD if unit == "classic" else [unit]
            data = {p: {a: [make(t, p, a, b, j) for j in range(1 if a in TRAD else count(b))]
                         for a in methods} for p in SPLITS}
            h = record(path/"prediction.json", data, 0)
            pred["workers"][tag][unit] = dict(sha=h)
    return orders, pred

def main():
    s, d, rev = location()
    allow_only(d, s/"run1", [])
    name, = sys.argv[1:]
    check(name.isalnum(), "tag")
    out = s/"probes"/name
    out.mkdir(mode=0o700)
    stage = date()
    data = pretend_metadata()
    flags, warnings = diagnose(data)
    check((flags, warnings) == indicators(data) and len(warnings) == 1, "diagnostics")
    check(flags["R"]["full"]["gin0"]["limited"] and flags["R"]["small"]["gcn"]["limited"]
          and not flags["M"]["small"]["wl"]["limited"] and flags["M"]["full"]["wl"]["limited"],
          "limits")
    orders, pred = pretend_predictions(out)
    corrupt = copy.deepcopy(pred)
    corrupt["workers"]["M-0"]["gin0"]["sha"] = "x"*64
    try:
        read_all(out, corrupt)
    except ValueError as exc:
        check("prediction hash" in str(exc), "hash error")
    else:
        raise AssertionError("bad hash accepted")
    for target in (out/"pred").glob("*/*/prediction.json"):
        private(target, 0)
    gathered = read_all(out, pred)
    hits = {}
    for t in TASKS:
        for p in SPLITS:
            hitters = mark(gathered[t][p], orders[t, p], 8 if t in ("M", "R") else 2)
            hits[t, p] = hitters
            ix = orders[t, p]
            for b in range(9):
                for a in ALL:
                    for j, values in enumerate(gathered[t][p][b][a]):
                        # 逐项直接比较，不使用向量化索引或自变量取反。
                        truth = [[int(values[pos] == 1), int(values[neg] == 0)]
                                 for _, pos, neg in ix]
                        check(hitters["small" if b < 8 else "full"][a][b % 8][j] == truth,
                              "independent pair match")
    result = evaluate(lambda t, p: hits[t, p], flags)
    audit = compare_report(lambda t, p: hits[t, p], flags, result)
    check(audit["claims"] == 32 and audit["contrasts"] == 224, "all claims")
    for p in SPLITS:
        check(result["claims"][f"M/small/{p}/gin0"]["passes"] and
              result["claims"][f"M/full/{p}/gin0"]["failed"] == ["unrestricted"],
              "restricted pilot")
        for n in ("small", "full"):
            cell = result["cells"][f"B2/{n}/{p}"]
            check(set(cell["first"]) == set(ALL) and all(v["accuracy"]["mean"] == .5
                  and v["pair"]["mean"] == 0 for v in cell["results"].values()),
                  "no cross-model pair credit")
        check(result["cells"][f"R/full/{p}"]["results"]["gin0"]["accuracy"]["mean"] == .2,
              "non-dyadic constant")
    check(holm({"a": .01, "b": .01, "c": .4}) == {"a": .03, "b": .03, "c": .4},
          "tied hypotheses")
    result["cells"]["B3/small/held"]["results"]["gin0"]["pair"]["mean"] += .00001
    try:
        compare_report(lambda t, p: hits[t, p], flags, result)
    except ValueError as exc:
        check("mismatch" in str(exc), "wrong corruption report")
    else:
        raise AssertionError("altered score accepted")
    edges = more_stats()
    chain = extra_files(out, pred)
    evidence = dict(code=rev, sources=sources(), mode="score_test", start=stage,
                    edge_cases=edges, mock_receipts=chain,
                    checked_predictions=626688, checks=audit, malformed_refused=True,
                    score_mutation_refused=True, success=True, formal_data=False, finished=date())
    print("verified", record(out/"receipt.json", evidence), audit, flush=True)


if __name__ == "__main__":
    main()
