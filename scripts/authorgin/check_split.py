"""临时人造图含重标号副本和冲突标签，验证 B 的分组和封存。"""
import os
import tempfile
from pathlib import Path

import numpy as np

from countgin.base import FOLDS, fingerprint, need, read_pack, record
from countgin.graphs import library
from countgin.isolation import metadata
from .gate import bound, environment, root
from .legacy import packed_arrays
from .partition import assign, slice_graphs, structural, write_folds


def artificial(classes):
    seq = np.arange(5, 105)
    coords, labels, sizes = [], [], []
    for j, n in enumerate(seq):
        a = np.stack((np.arange(n-2), np.arange(1, n-1)))
        edges = np.concatenate([a, a[::-1]], axis=1)
        coords.extend([edges, (n-1)-edges])
        sizes.extend([n, n])
        labels.extend([j % classes, (j+int(j == 0)) % classes])
    return packed_arrays(sizes, coords, labels)


def check(work, dll, c):
    data, groups = structural(artificial(c), dll)
    y = data["y"]
    need(np.array_equal(groups, np.repeat(np.arange(100), 2)), "重标号同组")
    folded, info = assign(y, groups)
    need(info["conflicts"] == 1 and info["groups"] == 100, "冲突组")
    base = work/str(c)
    files, sealed = write_folds(base, data, groups, folded)
    need(len(files) == 40 and len(sealed) == 20, "文件不全")
    for i in FOLDS:
        for side, mask in (("H", folded == i), ("V", folded == (i+1) % 10),
                           ("T", (folded != i) & (folded != (i+1) % 10))):
            f = base/f"{side}{i}.npz"
            if side == "H":
                need(metadata(f)[-1] == 0, "H 无保护")
                f.chmod(0o400)
            pack = read_pack(f, files[f.name])
            need(("y" in pack) == (side != "H") and np.array_equal(
                 pack["n"], data["n"][mask]), "标签泄漏或图序")
            rebuilt = slice_graphs(data, mask, True)
            need(all(np.array_equal(v, rebuilt[k]) for k, v in pack.items()), "错包")
            if side == "H":
                lab = base/f"Y{i}.npz"
                need(metadata(lab)[-1] == 0, "Y 无保护")
                lab.chmod(0o400)
                gold = read_pack(lab, files[lab.name])
                need(np.array_equal(gold["group"], groups[mask]) and
                     np.array_equal(gold["y"], y[mask]) and
                     gold["h_sha"].tobytes().hex() == files[f.name], "错配")
        need(not np.intersect1d(groups[folded == i], groups[folded != i]).size, "重叠")
    return dict(classes=c, groups=info["groups"], assignment=fingerprint(folded))


if __name__ == "__main__":
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "限 CPU")
    version = bound()
    env = environment()
    need(root().parent.name == "rank" and (root()/"tmp").is_dir(), "独立目录")
    with tempfile.TemporaryDirectory(dir=root()/"tmp") as tmp:
        dll = library(tmp)
        results = [check(Path(tmp), dll, c) for c in (2, 5)]
    print(record(root()/"reports"/("split-test-"+version[:10]+".json"),
                 dict(synthetic=True, commit=version, environment=env, checked=results)))
