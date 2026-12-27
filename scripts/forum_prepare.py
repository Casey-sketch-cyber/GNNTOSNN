"""05a 只在已获批的覆盖核查后执行。服务器个人源区，模型端不接收留出标签或周分组。"""
import argparse
from pathlib import Path

import numpy as np

from forum_archive import connect, new_folder, outside, part_files, read, require, save, sha, version, LOCK, PARTS
from forum_missing import check_coverage, read_missing
from forum_archive import timestamps
from forum_features import NODE_NAMES, TIME_WIDTH, FULL_WIDTH, scaler, tensors
from forum_tree import collect, select, SPLITS, DAY


def pack(path, **values):
    require(all(isinstance(v, np.ndarray) and not v.dtype.hasobject for v in values.values()), "禁止对象数组")
    with path.open("xb") as fp:
        np.savez_compressed(fp, **values)
    with np.load(path, allow_pickle=False) as archived:
        require(set(archived.files) == set(values) and
                all(np.array_equal(x, archived[k]) for k, x in values.items()), "归档回读失败")
    return sha(path)


def validate(rows, tag):
    pub, ts, parent, y, w = (rows[k] for k in ("pub", "ts", "parent", "y", "weeks"))
    a, b = SPLITS[tag]
    require(len(pub) == len(y) == len(w) == len(ts) == len(parent) and
            (a <= pub).all() and (pub <= ts[:, 0]).all() and (ts[:, -1]+DAY < b).all()
            and (w == (pub-a)//(7*DAY)).all() and np.isin(y, [0, 1]).all(), "划分或标签字段无效")


def build(folder, coverage, data, parts, head):
    observed = read(coverage/"coverage.json")
    require(observed["plan"] == LOCK and observed["inventory"] == sha(folder/"inventory.json")
            and len(observed["pieces"]) == PARTS, "核查来源不符")
    for i, (p, entry) in enumerate(zip(parts, observed["pieces"], strict=True)):
        require(p.resolve() == p and entry["part"] == i and entry["sha256"] == sha(p), "分区指纹不符")
    data.mkdir(mode=0o700)
    disclosure = {}
    with connect(data) as db:
        missing = read_missing(db, parts, observed["missing_roots"])
        items, counts, rejects = collect(db, parts, missing, disclosure)
        arrays, details = select(items)
    # 哈希排序后，用前 256 个训练键作第二条独立复核路径的查找条件。只存服务器个人源区。
    anchors = np.asarray([list(r[0]) for r in items["T"][:256]], dtype=np.uint8)
    del items
    pack(data/"local-train-anchors.npz", digests=anchors)
    files, primary = {}, None
    for tag in SPLITS:
        rows = arrays[tag]
        validate(rows, tag)
        x = tensors(rows["pub"], rows["ts"], rows["parent"])
        if tag != "H":
            require(len(np.unique(rows["y"])) == 2, "训练或验证集缺一类")
            if tag == "T":
                positives, n = int(rows["y"].sum()), len(rows["y"])
                primary = "accuracy" if n <= 5*positives <= 4*n else "balanced"
                files["stats.npz"] = pack(data/"stats.npz", **scaler(x))
            files[tag+".npz"] = pack(data/(tag+".npz"), **x, y=rows["y"])
        else:
            files["H-input.npz"] = pack(data/"H-input.npz", **x)
            files["H-local.npz"] = pack(data/"H-local.npz", y=rows["y"], weeks=rows["weeks"])
    schema = dict(nodes=list(NODE_NAMES), time_width=TIME_WIDTH, full_width=FULL_WIDTH)
    result = dict(commit=head, plan=LOCK, coverage_sha256=sha(coverage/"coverage.json"),
                  counts=counts, exclusions=rejects, splits=details, files=files, schema=schema,
                  missing_and_clock=disclosure,
                  primary=primary, numpy=np.__version__)
    save(data/"manifest.json", result)
    safe = dict(commit=head, plan=LOCK, splits={k: v["n"] for k, v in details.items() if k != "H"},
                files={s: files[s] for s in ("T.npz", "V.npz", "stats.npz")}, schema=schema, primary=primary)
    save(data/"train-source.json", safe)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--coverage", type=Path, required=True)
    ap.add_argument("--approved-sha256", required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    root = outside(args.dir)
    data = new_folder(root, args.output, "prefix-")
    covered = outside(args.coverage)
    require(covered.parent == data.parent == root and data.name.startswith("prefix-"), "目录异常")
    require(sha(covered/"coverage.json") == args.approved_sha256, "仅允许事先核准的覆盖记录")
    head = version(["source", "archive", "tree", "features", "prepare", "verify_prefix", "missing"])
    require(read(covered/"coverage.json")["commit"] == head, "覆盖和构建须使用同一提交")
    check_coverage(read(covered/"coverage.json"), (t[0] for t in timestamps()))
    try:
        result = build(root, covered, data, part_files(covered), head)
    finally:
        # 只限制日常误读。异常也封存，完整性由分步凭据另核。
        for name in ("H-input.npz", "H-local.npz"):
            if (data/name).exists():
                (data/name).chmod(0)
    for tag in SPLITS:
        faults = sum(result["exclusions"][tag].get(r, 0) for r in
                     ("invalid_parent", "wrong_depth", "missing_or_late_root"))
        require(faults*20 <= faults+result["splits"][tag]["eligible"], "结构错误超限")
    print("registered", head, sha(data/"manifest.json"))
    print(result["counts"], result["exclusions"], {k: v["n"] for k, v in result["splits"].items()})


if __name__ == "__main__":
    main()
