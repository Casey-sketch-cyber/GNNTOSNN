"""从指定作者原件独立生成 B 的外折包。仅按图结构判断同组。"""
import gc
import os

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from countgin.base import (FOLDS, digest, fingerprint, load_json, need, read_pack, record,
                           save_pack, stamp)
from countgin.features import kernel_library
from countgin.graphs import library, signatures, simple
from countgin.isolation import metadata
from .gate import DATA, admit, environment, official, root
from .intake import archive, read_graphs


def structural(data, dll):
    sizes = data["n"].astype(np.int32)
    ptr = np.r_[0, sizes.cumsum()].astype(np.int32)
    n, graphs = int(ptr[-1]), len(sizes)
    need(0 < n < 100_000_000 and 0 < graphs < 100_000 and (sizes > 0).all(),
         "节点数")
    m = data["m"]
    need((m % 2 == 0).all() and m.sum() == data["adj"].shape[1], "边数")
    base = np.repeat(ptr[:-1], m)
    gid = np.repeat(np.arange(graphs, dtype=np.int32), sizes)
    edge, fields = simple(gid, data["adj"].T+base[:, None])
    need(fields["loop_rows"] == fields["duplicate_undirected"] == 0, "边异常")
    need(np.array_equal(np.bincount(gid[edge[0]], minlength=graphs)*2, m), "图边界")
    colors = np.zeros((6, n), np.int32)
    need(dll.refine(n, edge.shape[1], *edge, colors.ravel(), 5) == 0, "WL 失败")
    return dict(**data, ptr=ptr, edge=edge, colors=colors), signatures(colors, ptr)


def assign(y, groups):
    total, c = len(y), int(y.max())+1
    need(np.array_equal(np.unique(y), np.arange(c)) and c in (2, 5), "类别")
    out = np.full(total, -1, np.int32)
    split = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=5301)
    for i, (tx, hx) in enumerate(split.split(np.zeros(total), y, groups)):
        need(not np.intersect1d(groups[tx], groups[hx]).size and (out[hx] < 0).all()
             and np.unique(y[hx]).size == c, "跨组或缺类")
        out[hx] = i
    need((out >= 0).all(), "未分配")
    rows = np.zeros((int(groups.max())+1, c), np.int64)
    np.add.at(rows, (groups, y), 1)
    sizes = rows.sum(axis=1)
    need(sizes.min() > 0, "组号不连续")
    return out, dict(fold_n=np.bincount(out).tolist(), assignment=fingerprint(groups, out),
                     groups=len(sizes), repeated_groups=int((sizes > 1).sum()),
                     conflicts=int(((rows > 0).sum(1) > 1).sum()), largest=int(sizes.max()),
                     fold_groups=[len(np.unique(groups[out == i])) for i in FOLDS])


def slice_graphs(data, mask, target):
    """原序有向 COO 用于 GIN 作者式，简单边用于其余模型，共用图序。"""
    n, m = data["n"][mask], data["m"][mask]
    keep = np.repeat(mask, data["n"])
    remap = np.cumsum(keep, dtype=np.int32)-1
    original = data["edge"][:, np.repeat(mask, data["m"]//2)]
    need(keep[original].all(), "端点丢失")
    ptr = np.r_[0, n.cumsum()].astype(np.int32)
    eptr = np.r_[0, (m//2).cumsum()].astype(np.int32)
    edge = np.ascontiguousarray(remap[original])
    adj = np.ascontiguousarray(data["adj"][:, np.repeat(mask, data["m"])])
    colors = np.ascontiguousarray(data["colors"][:, keep])
    # 重新从原序的单向边一一还原排序边；映射到的图序由同一 mask 唯一决定。
    short = adj[:, adj[0] < adj[1]].astype(np.int64)
    short += np.repeat(ptr[:-1], m//2)
    order = np.lexsort((short[1], short[0]))
    need(np.array_equal(short[:, order], edge) and ptr[-1] == colors.shape[1]
         and eptr[-1] == edge.shape[1], "切分后表示不一致")
    out = dict(n=n, m=m, ptr=ptr, eptr=eptr, adj=adj, edge=edge, colors=colors)
    if target:
        out["y"] = data["y"][mask]
    return out


def write_folds(path, data, group, fold):
    path.mkdir()
    files, seals = {}, {}
    for i in FOLDS:
        h, v = fold == i, fold == (i+1) % 10
        t = ~(h | v)
        need((t.astype(int)+v+h == 1).all(), "切分")
        for role, side in (("T", t), ("V", v), ("H", h)):
            x = slice_graphs(data, side, role != "H")
            f = path/f"{role}{i}.npz"
            files[f.name] = save_pack(f, x, sealed=role == "H")
            if role == "H":
                need("y" not in x, "外测标签")
                seals[f.name] = metadata(f)
            else:
                f.chmod(0o400)
                loaded = read_pack(f, files[f.name])
                need(loaded.keys() == x.keys() and
                     all(np.array_equal(loaded[k], x[k]) for k in loaded), "写入检查")
                del loaded
            del x
        # 逐行顺序一致，另绑定 H 字节摘要，防止同形包互换。
        labels = dict(y=data["y"][h], group=group[h],
                      h_sha=np.frombuffer(bytes.fromhex(files[f"H{i}.npz"]), np.uint8))
        f = path/f"Y{i}.npz"
        files[f.name] = save_pack(f, labels, sealed=True)
        seals[f.name] = metadata(f)
    return files, seals


def main():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "仅 CPU")
    version, auth = admit("partition")
    base = root()
    need(base.parent.name == "rank", "独立目录")
    report = base/"reports"/("split-test-"+auth["version"][:10]+".json")
    given = load_json(report, auth["test"])
    need(given["synthetic"] is True and given["commit"] == auth["version"] and
         [d["classes"] for d in given["checked"]] == [2, 5] and
         all(d["groups"] == 100 for d in given["checked"]) and
         given["environment"] == environment(), "合成核验")
    work = base/"organize"
    work.mkdir(mode=0o700)
    env = environment(True)
    dll = library(work)
    kernel = kernel_library(work)
    _, util = official()
    snapshots = {}
    with archive() as z:
        for key in DATA:
            original, info = read_graphs(z, key, util)
            need(info["text_sha256"] == auth["member"][key], "输入版本")
            data, group = structural(original, dll)
            fold, info_split = assign(data["y"], group)
            files, closed = write_folds(work/key, data, group, fold)
            snapshots[key] = dict(graphs=info["graphs"], text=info["text_sha256"],
                                  split=info_split, files=files, sealed=closed)
            del original, data, group, fold
            gc.collect()
            print(key, "prepared", flush=True)
    for key, rec in snapshots.items():
        for name, old in rec["sealed"].items():
            need(old == metadata(work/key/name) and old[-1] == 0, "外测已读")
    print(record(base/"reports/partition.json", dict(
        commit=version, time=stamp(), datasets=snapshots, environment=env,
        wl=digest(work/"count05b.so"), kernel=digest(kernel))))


if __name__ == "__main__":
    main()
