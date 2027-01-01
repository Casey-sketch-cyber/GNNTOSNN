"""05f 与 05g 的匿名复算。05g 的 Holm 集合与 05f 独立。"""
from __future__ import annotations

from itertools import product

import numpy as np

from branchpairs.spec import HELD as FOUR
from jointcount.metrics import GINS, RIVALS, SIZES, compute, contrast, decode, pack
from jointcount.recount import raw_rows, recalc, verify_scores
from jointcount.spec import ALL, HELD, TASKS
from synrace.common import NEURAL, check
from synrace.metrics import holm


def anonymous(indicators):
    """每对只留答对数量 0、1、2，抹去单对内部的正负方向。"""
    return {k: {s: "".join(map(str, decode(bits).sum(1).tolist())) for s, bits in v.items()}
            for k, v in indicators.items()}


def recover(counts):
    raw = {}
    for k, v in counts.items():
        raw[k] = {}
        for s, digits in v.items():
            check(len(digits) == 256 and set(digits) <= set("012"), "anonymized count")
            # 匿名 1 固定按 [1,0] 写回，后续只取每对的和与积。
            n = sum((0, 1, 3)[int(c)] << (2*i) for i, c in enumerate(digits))
            raw[k][s] = n.to_bytes(64, "little").hex()
    return raw


def d4(raw, flags):
    check(len(raw) == 162 and all(set(x) == set(FOUR) for x in raw.values()), "prediction count")
    cells, claims = {}, {}
    for size, split in product(SIZES, FOUR):
        name = f"D4/{size}/{split}"
        groups = {alg: pack(raw, "D4", split, size, alg) for alg in ALL}
        stats = {alg: row[0] for alg, row in groups.items()}
        for alg in ALL:
            v = stats[alg]
            v["limited"] = flags["D4/"+size][alg]["limited"]
            v["rank"] = 1+sum(z["accuracy"] > v["accuracy"] for z in stats.values())
        ranking = sorted(ALL, key=lambda a: stats[a]["rank"])
        top = min(stats[k]["rank"] for k in RIVALS)
        cells[name] = dict(results=stats, first=[k for k in ALL if stats[k]["rank"] == 1],
                           top_non_gin=[k for k in RIVALS if stats[k]["rank"] == top],
                           order=ranking, gin0_minus_gineps=contrast(groups["gin0"][1],
                                                                    groups["gineps"][1]))
        for a in GINS:
            peers = {}
            for b in RIVALS:
                peers[b] = dict(**contrast(groups[a][1], groups[b][1]),
                                pair_gap=stats[a]["pair"]-stats[b]["pair"])
            claims[name+"/"+a] = dict(tests=peers, p=max(j["p"] for j in peers.values()),
                                      min_gap=min(j["gap"] for j in peers.values()),
                                      min_lower=min(j["lower"] for j in peers.values()),
                                      min_pair_gap=min(j["pair_gap"] for j in peers.values()),
                                      restricted=[k for k in (a, *RIVALS) if stats[k]["limited"]])
    adjusted = holm({k: v["p"] for k, v in claims.items()})
    for key, v in claims.items():
        v["holm"] = adjusted[key]
        failures = {"gap": v["min_gap"] < .02, "whole": v["min_pair_gap"] <= 0,
                    "interval": v["min_lower"] <= 0, "holm": v["holm"] > .05,
                    "unrestricted": bool(v["restricted"])}
        v["failed"] = [k for k, z in failures.items() if z]
        v["passes"] = not v["failed"]
    return dict(cells=cells, claims=claims, passed=[k for k, c in claims.items() if c["passes"]],
                totals={k: dict(first=sum(k in z["first"] for z in cells.values()),
                                sole=sum([k] == z["first"] for z in cells.values())) for k in ALL})


def check_d4(raw, summary, constraints):
    checks, p = {}, {}
    n = 0
    for size, split in product(("small", "full"), ("same", "larger", "swap")):
        name = "D4/"+size+"/"+split
        source = {a: raw_rows(raw, "D4", size, split, a) for a in ALL}
        cell = summary["cells"][name]
        for a in ALL:
            row = cell["results"][a]
            check(row["accuracy"] == source[a][1] and row["pair"] == source[a][2]
                  and row["rank"] == 1+sum(j[1] > source[a][1] for j in source.values()),
                  "D4 score or ranking")
        check(set(cell["first"]) == {k for k in ALL
                                     if source[k][1] == max(j[1] for j in source.values())},
              "D4 winner")
        for alg in ("gin0", "gineps"):
            key = name+"/"+alg
            checks[key] = not any(constraints["D4/"+size][k]["limited"] for k in (alg, *ALL[2:]))
            p[key] = 0.
            for rival in ALL[2:]:
                x, y = source[alg], source[rival]
                diff, lo, hi, prob = recalc(x[0], y[0])
                pair = x[2]-y[2]
                review = summary["claims"][key]["tests"][rival]
                check(all(abs(review[k]-v) < 1e-9 for k, v in
                          zip(("gap", "lower", "upper", "p", "pair_gap"),
                              (diff, lo, hi, prob, pair), strict=True)), "D4 paired test")
                n += 1
                p[key] = max(p[key], prob)
                checks[key] &= diff >= .02 and pair > 0. and lo > 0.
    passed = []
    for key in p:
        adj = min(1., max(r*sum(s >= r for s in p.values()) for r in p.values() if r <= p[key]))
        call = checks[key] and adj <= .05
        item = summary["claims"][key]
        check(abs(item["holm"]-adj) < 1e-9 and call == item["passes"], "D4 correction")
        if call:
            passed.append(key)
    check(n == 96 and sorted(summary["passed"]) == sorted(passed), "D4 coverage")
    return dict(cells=6, rankings=60, comparisons=n, claim_count=12, passed=sorted(passed), valid=True)


def search_detail(records):
    result = {}
    for t, size, a in product(sorted({k.split("-")[0] for k in records}), SIZES, NEURAL):
        pairs = []
        restricted = t == "D4" and a in ("sage", "gat")
        for b in SIZES[size]:
            row = records[f"{t}-{b}"][a]
            values = row["screen"]
            start = 4 if restricted else 0
            ix = min(range(start, 8), key=lambda j: (-values[j]["valid"], values[j]["loss"], j))
            check(ix == row["chosen"] and all(x["grid"] == ix for x in row["confirm"]),
                  "selection inconsistent")
            pair = [max(z["valid"] for z in subset)/row["v_size"] for subset in
                    (values[:4], values[4:])]
            pairs.append(pair)
        raw, deg = np.mean(pairs, 0)
        result[f"{t}/{size}/{a}"] = dict(raw=float(raw), degree=float(deg),
                                         degree_minus_raw=float(deg-raw), by_bag=pairs,
                                         raw_eligible=not restricted)
    return result


def analyze(study, indicators, flags):
    check(study in ("05f", "05g"), "unknown study")
    tasks, splits = (TASKS, HELD) if study == "05f" else (("D4",), FOUR)
    raw = recover(indicators)
    scorer, checker = (compute, verify_scores) if study == "05f" else (d4, check_d4)
    summary = scorer(raw, flags)
    verification = checker(raw, summary, flags)
    check(all(k in summary["cells"] for k in ("/".join(t) for t in product(tasks, SIZES, splits))),
          "missing scenario")
    for name, cell in summary["cells"].items():
        for a in ALL:
            v = cell["results"][a]
            check(abs(v["accuracy"]-v["pair"]-.5*v["one_right"]) < 1e-12
                  and abs(v["pair"]+v["one_right"]+v["both_wrong"]-1) < 1e-12,
                  "pair arithmetic")
    return summary, verification
