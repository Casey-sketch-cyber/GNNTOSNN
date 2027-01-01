"""04p 只读核对和留档。评估已由训练进程完成，本程序不前向任何图。"""
from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np
import torch

from direct_export import read
from direct_guard import write_record
from gin_fair import EVIDENCE
from gin_learn import check_checkpoint, folders, read_row, validate
from gin_mech_probe import unpack_bits
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash, validation_count
from gnn2snn.teachers.state import seed_all, sha256, versions
from layer_data import project, source
from layer_heads import Job, PLAN, SEEDS, TAGS, build, initial

TRAIN = "e1f8b4731d9e92b90b31db06da0d7bc73fb3650a"
EXPECTED = {Job(a, s).key for a in TAGS for s in SEEDS}
TRACKED = ["configs", "src", "scripts", str(PLAN), str(EVIDENCE)]
FIELDS = ("epoch", "lr", "train_loss", "train_score", "val_loss", "val_score",
          "train_seconds", "val_seconds")


def locked():
    head = source()
    subprocess.run(["git", "merge-base", "--is-ancestor", TRAIN, head], check=True)
    # 可以添加复算脚本，锁定提交里的源码不可改。
    files = subprocess.check_output(["git", "diff", "--name-only", "--diff-filter=a",
                                     TRAIN, head, "--", *TRACKED])
    require(not files, "锁定的训练代码有变动")
    return head


def verify_reg(reg, check_files=None):
    require(reg["commit"] == TRAIN and reg["plan"] == lf(PLAN) and reg["teacher"] is None
            and reg["tags"] == list(TAGS) and reg["seeds"] == list(SEEDS)
            and set(reg["initial"]) == EXPECTED and set(reg["data"]) == {"train", "val"}
            and reg["versions"] == read(EVIDENCE)["versions"], "登记表不符")
    for split, n in (("train", 45000), ("val", 5000)):
        d = reg["data"][split]
        require(d["count"] == n and {d["source"]} ==
                {s["file"] for s in read(EVIDENCE)["splits"] if s["split"] == split}, "输入摘要变动")
        if check_files:
            path = check_files/"data"/(split+".pt")
            require(path.stat().st_mode & 0o777 == 0o400 and sha256(path) == d["file"], "数据改动")
    if check_files:
        require(reg["versions"] == versions() and reg["initial"] ==
                {k: v for s in SEEDS for k, v in initial(s).items()}, "初始参数复建失败")


def verify_item(row, reload, job, reg, identity):
    card = (job.seed-SEEDS[0]) % 2
    validate(row, job, TRAIN)
    require(row["card"] == card and all(w[0] == card for w in row["windows"])
            and row["versions"] == reg["versions"] and row["registration"] == identity
            and reg["initial"][job.key] == dict(parameters=row["parameters"], init=row["init"])
            and len(row["shuffle"]) == len(set(row["shuffle"])) == row["epochs"]
            and all(re.fullmatch("[0-9a-f]{64}", s) for s in row["shuffle"])
            and all(set(h) == set(FIELDS) for h in row["history"]), "编号、卡、初值或顺序不符")
    for h in row["history"]:
        validation_count(h["val_score"])
    hits = unpack_bits(reload["bitmap"])
    require(type(reload["train"]) is int and 0 <= reload["train"] <= 45000
            and reload["val"] == int(hits.sum()) == validation_count(row["val_score"])
            and reload == dict(key=job.key, training=content_hash(row),
                               weights=row["weights_sha256"], epoch=row["selected_epoch"],
                               val=reload["val"], train=reload["train"], bitmap=reload["bitmap"],
                               card=card), "重载或验证正确数不符")
    return hits


def compatible(rows):
    """按独立打乱流的逐轮摘要对齐。同编号最长序列为参照。"""
    ref = max((r["shuffle"] for r in rows), key=len)
    require(all(row["shuffle"] == ref[:row["epochs"]] for row in rows), "打乱序列不同")
    for left, right in zip(rows, rows[1:]):
        require(left["windows"][-1][2] < right["windows"][0][1], "同编号运行时段异常")


def diagnostic(state, tag):
    """各残差增量到类别对比分数的线性映射。只作事后结构描述。"""
    if tag[1] == "O":
        return None
    mode = tag[1]
    heads = [state[f"heads.{i}.weight"].detach().cpu().double()
             for i in range(1 if mode == "L" else 5)]
    div = 100 if ((tag.startswith("G") and tag != "GRa") or mode in "ST") else 1
    if mode in "LX":
        effective = [sum(heads)]*5
    else:
        if not tag.startswith("G"):
            heads = heads[1:]+heads[:1]
        effective = [sum(heads[i:]) for i in range(5)]
    out = torch.stack(effective)/div
    out = out - out.mean(1, keepdim=True)
    magnitude = out.flatten(1).norm(dim=1)
    # 所有深度共用矩阵时，最好的常矩阵拟合残差为 0。
    residual = (out-out.mean(0, keepdim=True)).norm()/out.norm().clamp(min=1e-30)
    return dict(norm=magnitude.tolist(), depth_variation=float(residual))


def inspect(root, reg, job, identity):
    row = read_row(root, job, TRAIN)
    reload = read(root/"reload"/(job.key+".json"))
    verify_item(row, reload, job, reg, identity)
    folder = folders(root, job)[0]
    require(row["last_sha256"] == sha256(folder/"last.pt"), "断点摘要不同")
    state = check_checkpoint(folder, row)
    seed_all(job.seed)
    net = build(job, job.config())
    before = diagnostic(net.state_dict(), job.tag)
    net.load_state_dict(state, strict=True)
    after = diagnostic(state, job.tag)
    return dict(training=row, reload=reload, diagnostic=dict(initial=before, selected=after))


def read_initial_group(tags):
    """只读已重载的完整组；不访问未完成断点或触发新评测。"""
    require(tags and len(set(tags)) == len(tags) and set(tags) <= set(TAGS), "未知对照")
    root = project()
    locked()
    reg = read(root/"registration.json")
    verify_reg(reg)
    identity = content_hash(reg)
    rows = {tag: [] for tag in tags}
    for seed in SEEDS:
        subset = []
        for tag in sorted(tags, key=TAGS.index):
            item = inspect(root, reg, Job(tag, seed), identity)
            rows[tag].append(item["reload"])
            subset.append(item["training"])
        compatible(subset)
    for tag, items in rows.items():
        print(tag, "V", sum(r["val"] for r in items)/400,
              "train", round(sum(r["train"] for r in items)/3600, 4),
              "correct", [r["val"] for r in items])


def archive(path, obj):
    content = json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True,
                         separators=(",", ":")).encode()
    with path.open("xb") as fp:
        with gzip.GzipFile(fileobj=fp, mode="wb", filename="", mtime=0) as gz:
            gz.write(content)
    return hashlib.sha256(content).hexdigest()


def archived(path):
    with gzip.open(path, "rt", encoding="utf-8") as fp:
        return json.load(fp)


def unpack(reg, rows):
    verify_reg(reg)
    require(set(rows) == EXPECTED, "记录数不符")
    hits, trains = {}, {}
    identity = content_hash(reg)
    for s in SEEDS:
        compatible([rows[Job(t, s).key]["training"] for t in TAGS])
    for tag in TAGS:
        v, tr = [], []
        for seed in SEEDS:
            job = Job(tag, seed)
            item = rows[job.key]
            v.append(verify_item(item["training"], item["reload"], job, reg, identity))
            tr.append(item["reload"]["train"])
        hits[tag], trains[tag] = np.stack(v), np.array(tr, dtype=np.int64)
    return hits, trains


def collect():
    root = project()
    head = locked()
    require(not (root/"export").exists(), "禁止覆盖归档")
    reg = read(root/"registration.json")
    verify_reg(reg, root)
    for kind in ("training", "reload"):
        require({p.stem for p in (root/kind).glob("*.json")} == EXPECTED, "登记数量不符")
    rows, trials = {}, {}
    for s in SEEDS:
        require(read(root/f"complete-{s}.json") == dict(commit=TRAIN, seed=s, tags=list(TAGS)),
                "完成标记不全")
        trial = read(root/f"trial-{s}.json")
        require(trial["commit"] == TRAIN and trial["seed"] == s and trial["card"] == (s-1211) % 2
                and set(trial["peaks"]) == {"IM", "IT", "GI", "ZL", "RSa"}
                and min(trial["peaks"].values()) > 0, "预检异常")
        trials[str(s)] = trial
        for tag in TAGS:
            job = Job(tag, s)
            rows[job.key] = inspect(root, reg, job, content_hash(reg))
        print("checked", s, flush=True)
    unpack(reg, rows)
    out = root/"export"
    out.mkdir(mode=0o700)
    write_record(out/"registration.json", reg)
    checksum = archive(out/"records.json.gz", rows)
    require(archived(out/"records.json.gz") == rows, "压缩往返失败")
    write_record(out/"audit.json", dict(training=TRAIN, collection=head,
                 trials=trials, runs=len(rows), files={p.name: sha256(p) for p in sorted(out.iterdir())},
                 uncompressed_sha256=checksum, checkpoint_matches=len(rows), validation_matches=len(rows),
                 data_rechecked=True, identical_shuffle_prefixes=True, recreated_initializations=len(rows),
                 test_evaluations=0))
    print("audited", len(rows), checksum)


if __name__ == "__main__":
    if sys.argv[1:] == ["collect"]:
        collect()
    elif sys.argv[1:2] == ["interim"]:
        read_initial_group(sys.argv[2:])
    else:
        raise SystemExit("请显式指定 collect 或 interim 和组名")
