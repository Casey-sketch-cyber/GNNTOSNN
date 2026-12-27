"""05b 仅数据准备。输出每一外折各自的 T、V、封存 H 和另行封存的计分标签。"""
import importlib.metadata
import sys
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from .base import (DATA, FOLDS, HERE, check, digest, fingerprint, guarded, need, record,
                   save_pack, stamp)
from .graphs import geometry, library, parse, subset


def split(y, g):
    n, k = len(y), int(y.max()+1)
    need(len(g) == n and np.array_equal(np.unique(g), np.arange(g.max()+1)), "组号")
    rows = np.zeros((g.max()+1, k), dtype=np.int64)
    np.add.at(rows, (g, y), 1)
    sizes = rows.sum(axis=1)
    conflicts = (rows > 0).sum(axis=1) > 1
    folds = np.full(n, -1, dtype=np.int32)
    scheme = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=5201)
    for i, (rest, held) in enumerate(scheme.split(np.zeros(n), y, g)):
        need(np.all(folds[held] < 0) and len(np.intersect1d(g[rest], g[held])) == 0
             and len(np.unique(y[held])) == k, "重叠或缺类")
        folds[held] = i
    need(np.all(folds >= 0) and folds.max() == 9, "漏折")
    return folds, {
        "classes": np.bincount(y).tolist(), "groups": len(sizes),
        "multiple_groups": int((sizes > 1).sum()), "in_multiple": int(sizes[sizes > 1].sum()),
        "conflict_groups": int(conflicts.sum()), "in_conflicts": int(sizes[conflicts].sum()),
        "largest": int(sizes.max()), "signature_correct_limit": int(rows.max(axis=1).sum()),
        "fold_classes": [np.bincount(y[folds == i]).tolist() for i in FOLDS],
        "fold_groups": [len(np.unique(g[folds == i])) for i in FOLDS],
        "fold_group_hash": fingerprint(folds, g),
    }


def partition(folder, graphs, groups, y, folds):
    files = {}
    for i in FOLDS:
        hold, valid = folds == i, folds == (i+1) % 10
        train = ~(hold | valid)
        need(len(np.unique(y[train])) == len(np.unique(y)), "训练集缺类")
        for letter, mask in (("T", train), ("V", valid), ("H", hold)):
            pack = subset(graphs, mask)
            if letter in ("T", "V"):
                pack["y"] = y[mask]
            name = f"{letter}{i}.npz"
            files[name] = save_pack(folder/name, pack, letter == "H")
        name = f"Y{i}.npz"
        files[name] = save_pack(folder/name, {"y": y[hold], "g": groups[hold]}, True)
    return files


def main(raw, dest):
    version, _ = guarded("prepare", "05b-prepare-approved.json",
                         [HERE/f for f in ("base.py", "graphs.cpp", "graphs.py", "prepare.py")])
    versions = {k: importlib.metadata.version(k) for k in
                ("numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "lightgbm")}
    need(versions == {"numpy": "2.5.5", "scipy": "1.18.1", "scikit-learn": "1.8.0",
                      "joblib": "1.5.3", "threadpoolctl": "3.6.0", "lightgbm": "4.6.0"},
         "环境版本不符")
    for name, _, _, _, expected in DATA.values():
        check(raw/(name+".zip"), expected)
    dest.mkdir(mode=0o700)
    meta = {"created": stamp(), "version": version, "packages": versions, "datasets": {}}
    dll = library(dest)
    meta["binary"] = digest(dest/"count05b.so")
    for key, (name, _, _, _, expected) in DATA.items():
        out = dest/key
        out.mkdir(mode=0o700)
        ptr, tags, edges, y, info = parse(raw/(name+".zip"), key)
        graphs, groups, audit = geometry(dll, key, ptr, tags, edges)
        folds, fold_info = split(y, groups)
        files = partition(out, graphs, groups, y, folds)
        meta["datasets"][key] = {"sha256": expected, "name": name, **info, **audit,
                                 "split": fold_info, "files": files}
        del graphs
        print(key, "sealed", flush=True)
    meta["finished"] = stamp()
    print(record(dest/"manifest.json", meta))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
