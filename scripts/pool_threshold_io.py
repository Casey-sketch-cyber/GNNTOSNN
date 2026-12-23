"""03c 数据边界与执行链。升级粒度只涉及本轮记录，03b 的来源照原规则核验。"""

import math
from pathlib import Path

import torch

import if_threshold_io as previous
from attribution_io import CASES, output, read
from gnn2snn.convert.attribution import GROUPS
from gnn2snn.convert.pool_threshold import sites
from gnn2snn.pool_threshold_gate import assess
from gnn2snn.teachers.state import sha256

PLAN = "c3b2b473cc077514ca797dfb76278dd125b8b321"
NODE = Path("results/stage1/if-threshold")
NODE_COMMIT = "e8d47d5088faa730cb9de6d1f3f7752b7bb258d6"
CHECKS = ("mnist-sp/gin", "cifar10-sp/gin", "mnist-sp/mlp")


def base_record(cell, seed):
    i = CASES.index((cell, seed))
    path = output(NODE, "100", cell, seed)
    value = sha256(path)
    published = read(NODE / "published-100.json")
    if len(published) != len(CASES) or published[i] != value:
        raise ValueError("03b 公开哈希清单不符")
    row = read(path)
    previous.metadata(row, NODE_COMMIT, "100", cell, seed)
    h, older = previous.history(row)
    if row["previous_sha256"] != h or [x["c"] for x in row["rows"]] != [0, 1, 2]:
        raise ValueError("旧 A 来源不符")
    for a, b in zip(older, row["rows"], strict=True):
        if b["old"] != a["methods"]["A"] or b["q"] != a["q"] or b["bounds"] != a["bounds"]:
            raise ValueError("旧 A、q 或组界被替换")
        previous.validate_lock(b["locked"])
    return value, row


def old_state(path, entry, device):
    # 先核对整份文件，随后核对每一组的阈值与档位和各偏移量。
    old, node = previous.restore(path, entry, device)
    obj = torch.load(path, weights_only=True, map_location=device)
    if previous.signatures(obj) != {k: entry["locked"][k] for k in ("old", "new")}:
        raise ValueError("前缀锁定表改变")
    return old, node, obj


def prefix_matches(kind, new, levels, prior):
    _, names = sites(kind)
    for g in GROUPS:
        for key in names:
            if (not torch.equal(new.tables[g][key], prior["new"]["tables"][g][key])
                    or not torch.equal(levels[g][key], prior["levels"][g][key])):
                raise ValueError("未改动前缀不一致")


def metadata(row, commit, phase, cell, seed):
    if row["spec"] != PLAN or row["phase"] != phase:
        raise ValueError("03c 登记提交或范围不符")
    previous.metadata(dict(row, spec=previous.PLAN), commit, phase, cell, seed)


def prerequisites(root, commit):
    differences = {}
    for i, cell in enumerate(CHECKS):
        record = read(root / f"check-{i}.json")
        metadata(record, commit, "check-gin", cell, 41)
        if (record["device"] != "cpu" or record["dtype"] != "torch.float64"
                or not all(record[k] is True for k in ("equal_theta", "equal_k", "prefix"))
                or record["c"] != 0):
            raise ValueError("独立复算的精度、档位或前缀不符")
        diffs = []
        for g in GROUPS:
            x, y = record["actual"][g], record["independent"][g]
            if not (0 <= x < math.inf and 0 <= y < math.inf):
                raise ValueError("非有限复算读数")
            diffs.append(abs(x-y))
        if record["max_difference"] != max(diffs) or max(diffs) > 1e-10:
            raise ValueError("双精度误差超限")
        differences[cell] = max(diffs)
    if set(root.glob("check-*.json")) != {root/f"check-{j}.json" for j in range(3)}:
        raise ValueError("复核清单不符")
    return differences


def verify_row(row, commit, phase, cell, seed, prior=None):
    metadata(row, commit, phase, cell, seed)
    h, node = base_record(cell, seed)
    if (row["node_sha256"] != h or any(row[k] != node[k] for k in previous.SCOPE)
            or (phase == "100" and row["input_sha256"] != node["input_sha256"])):
        raise ValueError("03b 版本、设备或训练图不符")
    for r, b in zip(row["rows"], node["rows"], strict=True):
        if (any(r[k] != b[k] for k in ("c", "q", "bounds", "cal_graph_sha256"))
                or r["cal_error"]["node"] != b["cal_error"]["new"]
                or r["cal_error"]["old"] != b["cal_error"]["old"]
                or r["locked"]["old"] != b["locked"]["old"] or r["prefix"] is not True):
            raise ValueError("校准来源或锁定表不符")
        previous.validate_lock(r["locked"])
        if phase == "100":
            if r["old"] != b["old"] or r["node"] != b["new"]:
                raise ValueError("原读数被重放值替换")
            for m in ("old", "node"):
                x = r["replayed"][m]
                if (not 0 <= x < math.inf or
                        r["replay_difference"][m] != abs(x-r[m]["channel"]["error"])):
                    raise ValueError("重放读数或差值缺失")
        elif phase == "101":
            base = prior["rows"][r["c"]]
            if (any(r[k] != base[k] for k in ("locked", "cal_error", "cal_graph_sha256"))
                    or r["replayed"] is not None or r["replay_difference"] is not None):
                raise ValueError("附加确认应复用锁表并在新图上评测")
        else:
            raise ValueError("仅允许训练图")


def collect(root, commit, phase):
    if phase not in ("100", "101"):
        raise ValueError("仅允许训练图")
    rows, paths = [], []
    for cell, seed in CASES:
        path = output(root, phase, cell, seed)
        paths.append(path)
        row = read(path)
        prior = None
        if phase == "101":
            p = output(root, "100", cell, seed)
            if sha256(p) != row["prior_sha256"]:
                raise ValueError("100 记录哈希不符")
            prior = read(p)
        verify_row(row, commit, phase, cell, seed, prior)
        rows.append(row)
    if set((root/phase).rglob("*.json")) != set(paths):
        raise ValueError("存在额外记录")
    return rows, assess(rows)


def release(root, commit, published):
    prerequisites(root, commit)
    rows, data = collect(root, commit, "100")
    if not data["verdicts"]["primary"]:
        raise ValueError("种子 100 未过，禁止 101")
    expected = [sha256(output(root, "100", *case)) for case in CASES]
    if not published or read(published) != expected:
        raise ValueError("先公布种子 100 的记录和清单")
    return rows
