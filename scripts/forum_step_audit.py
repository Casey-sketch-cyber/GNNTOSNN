"""05a 阶段核查。冻结时核对 T、V 类别总数。两步都只检查留出文件的元数据。"""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

import numpy as np


def digest(p):
    if p.is_symlink() or not p.is_file():
        raise ValueError("清单路径异常")
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(p):
    if p.is_symlink() or not p.is_file():
        raise ValueError("缺失运行记录")
    return json.loads(p.read_bytes())


def stamp(ns):
    return datetime.fromtimestamp(ns/1.e9, tz=timezone.utc).isoformat()


def classes_for(root, registered):
    source = root/"training"/"train-source.json"
    assert registered["source"] == digest(source)
    approved = read(source)
    classes = {}
    for split in ("T", "V"):
        p = source.parent/(split+".npz")
        assert digest(p) == approved["files"][p.name]
        with np.load(p, allow_pickle=False) as z:
            y = z["y"]
        assert len(y) == approved["splits"][split] and set(np.unique(y)) == {0, 1}
        pos = int(y.sum())
        classes[split] = dict(n=len(y), positive=pos, positive_pct=100*pos/len(y))
    cnt = classes["T"]
    primary = "accuracy" if cnt["n"] <= 5*cnt["positive"] <= 4*cnt["n"] else "balanced"
    assert primary == registered["primary"] == approved["primary"]
    fixed = read(root/"models"/"constant-00-0"/"record.json")
    assert fixed["threshold"] == (0. if 2*classes["V"]["positive"] >= classes["V"]["n"]
                                  else math.nextafter(1., 2.))
    classes["primary"] = primary
    classes["majority_prediction"] = "positive" if fixed["threshold"] == 0. else "negative"
    return classes


def active_workers(root):
    live = 0
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            if p.stat().st_uid != os.geteuid():
                continue
            argv = (p/"cmdline").read_bytes().split(b"\0")
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        if b"scripts/forum_execute.py" in argv and os.fsencode(root) in argv:
            live += 1
    return live


def inspect(kind, root, base, job, decision):
    if not __debug__ or sys.platform != "linux":
        raise RuntimeError("需在服务器上启用断言")
    assert kind in ("frozen", "sealed")
    registered = read(root/"registered.json")
    assert registered["approval"] == digest(decision)
    proof = read(decision)
    assert registered["commit"] == proof["commit"] and base.name == proof["prefix"] and root.name == proof["run"]
    assert not any(os.path.lexists(root/x) for x in ("halt", "label-opened.json", "results.json", "weekly.json"))
    if kind == "frozen":
        assert not any(os.path.lexists(root/k) for k in ("input-opened.json", "input.npz", "released.json",
                       "infer-start.json", "infer-done.json", "sealed.json"))
    live = active_workers(root)
    assert live == 0
    expected = dict(proof["closed_ns"])
    if kind == "sealed":
        expected["H-input.npz"] = str(read(root/"released.json")["reclosed_ns"])
    note = {}
    for member in ("H-input.npz", "H-local.npz"):
        path = base/member
        st = path.stat()
        assert not path.is_symlink() and st.st_mode & 0o777 == 0 and str(st.st_ctime_ns) == expected[member]
        note[member] = dict(mode=oct(st.st_mode & 0o777), ns=str(st.st_ctime_ns))
    stage = {}
    for key in ("screen", "confirm")+(("infer",) if kind == "sealed" else ()):
        b, e = read(root/(key+"-start.json")), read(root/(key+"-done.json"))
        lanes = 16 if key == "confirm" else 17
        assert len(set(b["lanes"])) == len(e["lanes"]) == lanes and b["lanes"] == e["lanes"]
        assert e["start"] == digest(root/(key+"-start.json")) and b["time_ns"] < e["time_ns"]
        stage[key] = dict(utc_start=stamp(b["time_ns"]), utc_done=stamp(e["time_ns"]),
                          seconds=(e["time_ns"]-b["time_ns"])/1e9, lanes=lanes)
    outputs = len(list((root/"outputs").iterdir()))
    assert outputs == (0 if kind == "frozen" else 90)
    chosen = read(root/"chosen.json")["models"]
    selected = {k: dict(index=v["index"], auc=v["mean_auc"][v["index"]], config=v["config"], edges=v["edges"])
                for k, v in chosen.items()}
    classes = classes_for(root, registered) if kind == "frozen" else {}
    log = job.read_text(encoding="utf8").splitlines()
    bad = re.compile(r"warning|error|invalid|\bnan\b|rejected|halted|traceback|exception|infinite", re.I)
    flags = [q for q in log if not q.lstrip().startswith('"max_auc_error"') and bad.search(q)]
    return dict(stage=kind, classes=classes, commit=registered["commit"], modes=note, events=stage,
                review=selected, anchor=digest(root/(kind+".json")), registered=digest(root/"registered.json"),
                chosen=digest(root/"chosen.json"), frozen=digest(root/"frozen.json"),
                opened_label=False, halt=False, outputs=outputs, live_workers=live, warning_lines=len(flags),
                clean_intervals=log.count("no-active-forum-workers 0"), completed=sum(" completed " in s for s in log))


if __name__ == "__main__":
    print(json.dumps(inspect(sys.argv[1], *map(Path, sys.argv[2:])), sort_keys=True, allow_nan=False))
