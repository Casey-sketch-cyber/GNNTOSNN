"""03b 只读训练图。核对旧记录、调试划分及只保存于服务器的锁定表。"""

import hashlib
import json
import math
from pathlib import Path

import torch

from attribution_io import CASES, ORIGINAL, output, read, source
from gnn2snn.convert.attribution import GROUPS, Calibration
from gnn2snn.if_threshold_gate import assess
from gnn2snn.stage1 import digest, indices, order
from gnn2snn.teachers.state import sha256

PLAN = "786418081241ca6b619df5a8d81d3b2bfd3b3d1d"
PREVIOUS = "59cc963d37ca834f0646618dc970dee04f859d52"
OLD = ORIGINAL / "attribution"
LOCK = Path("configs/stage1/if-threshold/splits.json")
SCOPE = ("cell", "seed", "config", "teacher_commit", "config_sha256", "weights_sha256",
         "graphs_sha256", "archive_sha256", "steps", "count", "calibration_sha256",
         "versions", "device", "dtype", "gpu", "batch_size")
MODES = {"A": GROUPS}


def partition(dataset, n, stage):
    if stage not in ("100", "101", "check-gin"):
        raise ValueError("仅允许训练图")
    spec = read(LOCK)[dataset]
    if n != spec["train"]:
        raise ValueError("训练图数量不符")
    cal, ids = indices(n)
    if [digest(i) for i in cal] != spec["calibration_sha256"] or digest(ids) != spec["100"]:
        raise ValueError("种子 100 划分不符")
    if stage == "101":
        excluded = torch.cat([*cal, ids])
        rows = order(n, 101)
        ids = rows[~torch.isin(rows, excluded)][:1000]
        if digest(ids) != spec["101"] or torch.isin(ids, excluded).any():
            raise ValueError("附加确认图不符")
    return cal, ids


def history(row):
    path = output(OLD, "debug", row["cell"], row["seed"])
    original = read(path)
    if (original["commit"] != PREVIOUS or original["validation"]
            or original["phase"] != "debug" or any(row[k] != original[k] for k in SCOPE)
            or original["indices_sha256"] != read(LOCK)[row["config"]["dataset"]]["100"]
            or [r["c"] for r in original["rows"]] != [0, 1, 2]):
        raise ValueError("与 03a 来源、精度或划分不符")
    return sha256(path), original["rows"]


def fingerprint(tensors):
    h = hashlib.sha256()
    for key, value in sorted(tensors.items()):
        a = value.detach().cpu().contiguous().numpy()
        h.update(json.dumps([key, str(a.dtype), a.shape]).encode() + b"\n")
        h.update(a.tobytes())
    return h.hexdigest()


def pack(old, new, levels):
    return {"old": vars(old), "new": vars(new), "levels": levels}


def signatures(state):
    out = {}
    for variant in ("old", "new"):
        plan = state[variant]
        out[variant] = {}
        for g in GROUPS:
            table = plan["tables"][g]
            entry = dict(theta_sha256=fingerprint(table),
                         offset_sha256=fingerprint({"bias": plan["offsets"]["A", g]}))
            if variant == "new":
                ks = state["levels"][g]
                k = torch.cat([v.flatten() for v in ks.values()]).cpu()
                levels = torch.cat([v.flatten() for v in table.values()]).cpu()
                hist = torch.bincount(k, minlength=33).tolist()
                entry.update(k_sha256=fingerprint(ks), count=k.numel(), histogram=hist,
                             first=hist[0]/len(k), last=hist[-1]/len(k),
                             floor=int((levels == .001).sum()), floor_rate=int((levels == .001).sum())/len(k))
            out[variant][g] = entry
    return out


def freeze(path, state):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as f:
        torch.save(state, f)
    tmp.replace(path)
    return dict(file_sha256=sha256(path), **signatures(state))


def restore(path, meta, device):
    if sha256(path) != meta["locked"]["file_sha256"]:
        raise ValueError("锁定表文件不符")
    state = torch.load(path, map_location=device, weights_only=True)
    fingerprints = signatures(state)
    if any(fingerprints[k] != meta["locked"][k] for k in fingerprints):
        raise ValueError("阈值、档位或偏移不符")
    old, new = (Calibration(**state[k]) for k in ("old", "new"))
    if (old.c != new.c or new.c != meta["c"] or old.q != meta["q"] or new.q is not None
            or not torch.equal(old.bounds, new.bounds) or old.bounds.tolist() != meta["bounds"]):
        raise ValueError("校准参数不符")
    return old, new


def metadata(row, commit, phase, cell, seed):
    original = source(cell, seed)
    spec = read(LOCK)[cell.split("/")[0]]
    check = phase == "check-gin"
    if (row["spec"] != PLAN or row["commit"] != commit or row["seed"] != seed
            or row["cell"] != cell or row["phase"] != phase or row["validation"]
            or row["steps"] != 4 or row["count"] != 1000 or row["batch_size"] != (128 if check else 512)
            or row["teacher_commit"] != original["commit"]
            or row["calibration_sha256"] != spec["calibration_sha256"][:1 if check else 3]
            or row["indices_sha256"] != spec["100" if check else phase]
            or any(row[k] != original[k] for k in ("weights_sha256", "config", "config_sha256",
                                                    "archive_sha256"))):
        raise ValueError("执行版本、来源、图数、步骤或划分不符")


def check_error(record):
    original = read(OLD / "check-gin.json")
    if (record["device"] != "cpu" or record["dtype"] != "torch.float64"
            or original["commit"] != PREVIOUS or original["q"] != record["q"]
            or record["previous_sha256"] != sha256(OLD / "check-gin.json")
            or not record["equal_k"] or not record["equal_theta"]
            or original["weights_sha256"] != record["weights_sha256"]):
        raise ValueError("核验路径或阈值档位不一致")
    diffs = []
    for g in GROUPS:
        for actual, ref in ((record["new"][g], record["reference"][g]),
                            (record["old"][g], original["actual"]["A."+g])):
            if not (math.isfinite(actual) and math.isfinite(ref) and min(actual, ref) >= 0):
                raise ValueError("独立复核误差异常")
            diffs.append(abs(actual - ref))
    return max(diffs)


def prerequisite(root, commit):
    record = read(root / "check-gin.json")
    metadata(record, commit, "check-gin", "mnist-sp/gin", 41)
    err = check_error(record)
    if err != record["max_difference"] or err > 1e-10:
        raise ValueError("双精度核验未过")
    return err


def validate_lock(lock):
    def check(key):
        if not isinstance(key, str) or len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("锁定哈希格式错误")

    check(lock["file_sha256"])
    for g in GROUPS:
        for name in ("old", "new"):
            for field in ("theta_sha256", "offset_sha256"):
                check(lock[name][g][field])
        m = lock["new"][g]
        check(m["k_sha256"])
        hist, n = m["histogram"], m["count"]
        if (len(hist) != 33 or any(type(x) is not int or x < 0 for x in hist)
                or sum(hist) != n or n <= 0 or not 0 <= m["floor"] <= n
                or m["first"] != hist[0]/n or m["last"] != hist[-1]/n
                or m["floor_rate"] != m["floor"]/n):
            raise ValueError("阈值档位统计异常")


def collect(root, commit, phase):
    if phase not in ("100", "101"):
        raise ValueError("仅允许训练图")
    rows, expected = [], set()
    for cell, seed in CASES:
        path = output(root, phase, cell, seed)
        expected.add(path)
        row = read(path)
        metadata(row, commit, phase, cell, seed)
        h, previous = history(row)
        if row["previous_sha256"] != h:
            raise ValueError("03a 原记录哈希不符")
        if phase == "101":
            prior_path = output(root, "100", cell, seed)
            prior = read(prior_path)
            if (row["prior_sha256"] != sha256(prior_path) or
                    any(prior[k] != row[k] for k in SCOPE)):
                raise ValueError("附加确认未匹配种子 100")
        for c, (current, old) in enumerate(zip(row["rows"], previous, strict=True)):
            if current["c"] != c or current["bounds"] != old["bounds"] or current["q"] != old["q"]:
                raise ValueError("原组界或 q 未复现")
            validate_lock(current["locked"])
            if phase == "100":
                if current["old"] != old["methods"]["A"]:
                    raise ValueError("原读数被替换")
            elif any(current[key] != prior["rows"][c][key]
                     for key in ("locked", "cal_error", "cal_graph_sha256")):
                raise ValueError("换表或重新校准")
        rows.append(row)
    if set((root / phase).rglob("*.json")) != expected:
        raise ValueError("存在额外记录")
    return rows, assess(rows)


def release(root, commit):
    prerequisite(root, commit)
    records, result = collect(root, commit, "100")
    if not result["verdicts"]["primary"]:
        raise ValueError("种子 100 未通过，不运行 101")
    return records
