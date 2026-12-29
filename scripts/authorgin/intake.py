"""只核验锁定的两个成员。独立逐行构图与上游加载器相互检查。"""
import contextlib
import gc
import hashlib
import io
import os
import zipfile
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import KFold, StratifiedKFold

from countgin.base import ROOT, check, fingerprint, load_json, need, record, save_pack, stamp
from .gate import DATA, SOURCE, admit, environment, git, official, root, upstream
from .legacy import legacy_folds, packed_arrays
from .exact import pack_one


@contextlib.contextmanager
def archive():
    path = upstream()/"dataset.zip"
    lock = load_json(SOURCE)
    need(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
         and path.stat().st_mode & 0o777 == 0, "归档封存")
    path.chmod(0o400)
    try:
        check(path, lock["sha256"]["dataset.zip"])
        need(git("hash-object", str(path)) == lock["blob"]["dataset.zip"], "归档对象号")
        with zipfile.ZipFile(path) as obj:
            yield obj
    finally:
        path.chmod(0)


def read_graphs(z, key, util):
    name, total, classes = DATA[key]
    member = f"dataset/{name}/{name}.txt"
    need(z.namelist().count(member) == 1 and z.getinfo(member).file_size < 200_000_000,
         "指定成员不唯一或过大")
    data = z.read(member)
    text = data.decode("ascii")

    def single(fname, mode):
        need(fname == member and mode == "r", "作者加载器越界")
        return io.StringIO(text)

    with patch.object(util, "open", single, create=True):
        graphs, c = util.load_data(name, False)
    f = io.StringIO(text)
    need(len(graphs) == total == int(f.readline()) and classes == c, "图数或类别数")
    label_order, tags, y, coords, sizes = {}, set(), [], [], []
    highest = isolates = sparse = 0
    for graph in graphs:
        n, original = map(int, f.readline().split())
        expected = label_order.setdefault(original, len(label_order))
        need(n > 0 and n == len(graph.g) and graph.label == expected, "标签或节点数")
        y.append(expected)
        sizes.append(n)
        need(graph.node_features.shape == (n, 1) and bool((graph.node_features == 1).all()),
             "应为一维常数")
        degrees = []
        for j in range(n):
            tag, degree, *neighbors = map(int, f.readline().split())
            tags.add(tag)
            need(degree == len(neighbors) == len(set(neighbors)) and
                 j not in neighbors and set(neighbors) == set(graph.g[j]), "邻接与作者不一致")
            degrees.append(degree)
        need(sum(degrees) == 2*graph.g.number_of_edges(), "无向边对")
        highest = max(highest, max(degrees))
        sparse += int(0 in degrees)
        isolates += degrees.count(0)
        coords.append(pack_one(n, graph.edge_mat.numpy()))
    need(not f.read().strip() and len(tags) == 1 and len(label_order) == classes, "常数或尾部")
    arrays = packed_arrays(sizes, coords, y)
    totals = dict(graphs=total, nodes=sum(sizes), edges=int(arrays["m"].sum())//2,
                  min_nodes=min(sizes), max_nodes=max(sizes), max_degree=highest,
                  graphs_with_isolates=sparse, isolates=isolates)
    old = load_json(ROOT/"results/reddit-gin/manifest.json")["datasets"][key]
    return arrays, dict(totals, classes=classes, categories=len(tags),
                        comparison_05b={k: v == old[k] for k, v in totals.items()},
                        text_sha256=hashlib.sha256(data).hexdigest(),
                        label_counts=np.bincount(arrays["y"]).tolist())


def split(y, c):
    folded = legacy_folds(y)
    for k in range(c):
        local = folded[y == k]
        for i, (_, v) in enumerate(KFold(10, shuffle=True, random_state=0).split(local)):
            need(np.array_equal(np.flatnonzero(local == i), v), "分折语义")
    current = np.full_like(folded, -1)
    for i, (_, v) in enumerate(StratifiedKFold(10, shuffle=True, random_state=0).split(y, y)):
        current[v] = i
    need((current >= 0).all() and all(len(np.unique(y[folded == i])) == c
                                      for i in range(10)), "缺类")
    return folded, dict(fold_n=np.bincount(folded).tolist(),
                        historical_assignment=fingerprint(folded),
                        modern_assignment=fingerprint(current),
                        different_fold_id=int(np.count_nonzero(current != folded)))


def main():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "仅 CPU")
    sha, auth = admit("intake")
    base = root()
    check(base/"reports"/auth["parity_file"], auth["parity"])
    env = environment(True)
    work = base/"author"
    work.mkdir(mode=0o700)
    _, util = official()
    stats = {}
    with archive() as z:
        for key, (_, _, c) in DATA.items():
            arrays, info = read_graphs(z, key, util)
            arrays["fold"], folds = split(arrays["y"], c)
            f = work/(key+".npz")
            stats[key] = dict(info, **folds, archive=save_pack(f, arrays))
            f.chmod(0o400)
            del arrays
            gc.collect()
            print("checked", key, flush=True)
    print(record(base/"reports"/"intake.json", dict(created=stamp(), commit=sha,
                 environment=env, upstream=load_json(SOURCE)["commit"], datasets=stats)))


if __name__ == "__main__":
    main()
