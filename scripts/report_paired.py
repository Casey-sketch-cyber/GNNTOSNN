"""05f/05g 只从封存结果取证，导出无图、无类别预测、无配对键的复算材料。"""
from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from branchpairs.evaluate import limitations
from branchpairs.spec import checked_root, lock
from jointcount.freeze import flags
from jointcount.metrics import compute, tuning
from jointcount.spec import checkin, input_lock, verify
from paired_stats import analyze, anonymous, d4, search_detail
from paired_tables import comparisons, scores, tables, training
from synrace.common import check, digest, encode, fetch, filehash, record, write

FILES = ["prepared", "registered", "screen", "confirm", "frozen", "release", "predicted", "scored"]
DIRS = {"05f": "joint-counts", "05g": "branch-pairs"}
EVIDENCE = "evidence.json.gz"


def take(root, study):
    f = study == "05f"
    (input_lock if f else lock)(root)
    data = {k: verify(root, k) for k in FILES}
    by_file = {k: filehash(root/(k+".json")) for k in FILES}
    last = data.pop("scored")
    original = last["indicators"]
    check(last["locked"] and last["prediction_sha"] == by_file["predicted"]
          and last["commit"] == data["frozen"]["commit"], "score link")
    data["scores"] = anonymous(original)
    data["digests"] = by_file
    data["study"] = study
    if f:
        data["witness"] = fetch(root/"witness.json")
    expected = (compute if f else d4)(original, data["frozen"]["constraints"])
    return data, expected


def validate(data, study):
    f = study == "05f"
    check(data["study"] == study and set(data["digests"]) == set(FILES), "receipt list")
    for k in FILES[:-1]:
        receipt = dict(sha=digest(encode(data[k])), data=data[k])
        check(digest(encode(receipt)) == data["digests"][k], "receipt hash "+k)
    reg, pre, fr, out = (data[k] for k in ("registered", "prepared", "frozen", "predicted"))
    tr, ev = reg["commit"], fr["commit"]
    check(tr == fr["fit"] == data["screen"]["commit"] == data["confirm"]["commit"]
          and ev == data["release"]["commit"] == out["commit"], "study commits")
    sha = data["digests"]
    check((reg["input_sha"] if f else reg["input"]) == fr["input"] == sha["prepared"] ==
          out["blind"] == data["release"]["blind"] and
          all(fr["source"][k] == v for k, v in (pre["source"] | reg["source"]).items())
          and fr["screened"] == sha["screen"] and fr["confirmed"] == sha["confirm"]
          and data["screen"]["choices"] == data["confirm"]["choices"]
          and len(data["screen"]["receipts"]) == (1872 if f else 468)
          and len(data["confirm"]["receipts"]) == (504 if f else 126), "training chain")
    check(fr["fits"] == (2232 if f else 558) and fr["classic_grids"] == (7848 if f else 2340)
          and len(fr["records"]) == (36 if f else 9)
          and fr["constraints"] == (flags if f else limitations)(fr["records"]), "flags or counts")
    check(out["locked"] and out["frozen"] == sha["frozen"] == data["release"]["frozen"]
          and out["models"] == fr["predictions"] == len(data["scores"]) == (648 if f else 162)
          and out["samples"] == 1536*out["models"] and set(out["sha256"]) == set(data["scores"]),
          "prediction completeness")
    if f:
        check(data["witness"]["official_graphs"] == 0 and not data["witness"]["trained"]
              and len(data["witness"]["tasks"]) == 4, "unregistered witness")
        for name, value in data["witness"]["tasks"].items():
            check(value["count"] == 620 and all(v["exact"] == 620 for v in
                  value["architectures"].values()), "expression "+name)
    else:
        check(all(v["exact"] == 150 for v in pre["witness"].values()), "D4 witness")
    materials = pre["tasks"] if f else {"D4": pre["task"]}
    check(len(materials) == (4 if f else 1), "study tasks")
    for t, mat in materials.items():
        check(mat["distinct"] == 4096 and sum(r["pairs"] for r in mat["checks"].values()) == 2048,
              "unique graphs")
        for x in mat["checks"].values():
            check(x["max_abs_marginal_error"] < 1.e-9 and x["first_wl"] == int(t[-1])
                  and x["identical_rounded_features"] == x["identical_old_histograms"] == x["pairs"],
                  "statistics control")
            if not f:
                check(x["first_degree_joint"] == 3 and x["identical_color_joint"] == x["pairs"]
                      and x["integer"]["worst_change"] < 1.e-9, "structural control")
            else:
                check(x["first_joint"] == int(t[-1]), "color control")
    for bag, rows in fr["records"].items():
        chosen = data["screen"]["choices"][bag if f else bag.split("-")[1]]
        check(all(rows[k]["chosen"] == v for k, v in chosen.items()), "grid changed")


def outputs(study, data):
    validate(data, study)
    fr = data["frozen"]
    summary, verified = analyze(study, data["scores"], fr["constraints"])
    search = search_detail(fr["records"])
    if study == "05f":
        check(tuning(fr["records"]) == {k: {i: j for i, j in v.items() if i != "raw_eligible"}
                                       for k, v in search.items()}, "degree diagnostic")
    text = {"training.md": training(fr, study, search), "tables.md": tables(study, summary),
            "comparisons.csv": comparisons(summary), "scores.csv": scores(summary, fr["records"])}
    check(len(text["scores.csv"].splitlines()) == 1+3*fr["predictions"] and
          len(text["comparisons.csv"].splitlines()) == 1+verified["comparisons"], "CSV sizes")
    return summary, verified, search, text


def publish(root, head, study):
    base = root/"export"
    check(not base.exists(), "no overwrite")
    data, expected = take(root, study)
    raw = encode(data)
    summary, verified, search, text = outputs(study, json.loads(raw))
    check(summary == expected, "discarding orientation changed a score")
    base.mkdir(mode=0o700)
    write(base/EVIDENCE, gzip.compress(raw, compresslevel=9, mtime=0))
    check(json.loads(gzip.decompress((base/EVIDENCE).read_bytes())) == data, "round trip")
    record(base/"summary.json", summary)
    record(base/"selection.json", search)
    for k, v in text.items():
        write(base/k, v.encode("utf-8"))
    record(base/"verified.json", dict(commit=head, checks=verified, study=study,
           evidence_sha=digest(raw), official_predictions=data["predicted"]["samples"],
           retained_orientation=False, original_reproduced=True,
           files={p.name: filehash(p) for p in sorted(base.iterdir())}))
    print(study, verified, summary["totals"])


def reproduce(base, study):
    receipt = json.loads((base/"verified.json").read_text(encoding="utf8"))
    for f, h in receipt["files"].items():
        check(Path(f).name == f and filehash(base/f) == h, "export hash "+f)
    raw = gzip.decompress((base/EVIDENCE).read_bytes())
    check(receipt["evidence_sha"] == digest(raw) and receipt["study"] == study, "archive hash")
    summary, verified, search, text = outputs(study, json.loads(raw))
    check(verified == receipt["checks"] and
          summary == json.loads((base/"summary.json").read_text(encoding="utf8")) and
          search == json.loads((base/"selection.json").read_text(encoding="utf8")) and
          all((base/k).read_text(encoding="utf8") == v for k, v in text.items()), "recalculation")
    print(study, "reproduced", verified)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("study", choices=list(DIRS))
    p.add_argument("action", choices=("publish", "verify"))
    args = p.parse_args()
    root, head = (checkin if args.study == "05f" else checked_root)()
    if args.action == "publish":
        publish(root, head, args.study)
    else:
        reproduce(Path("results")/DIRS[args.study], args.study)
