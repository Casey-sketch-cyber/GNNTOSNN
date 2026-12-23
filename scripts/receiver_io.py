"""03e 的执行凭证。锁表、逐对差值与索引仅留在实验服务器。"""
import json
import re
from pathlib import Path

import torch

import if_threshold_io as node
from attribution_io import output, read
from pool_threshold_io import base_record
from gnn2snn.convert.receiver_timing import ARMS, CODES, SITES, validate_plan
from gnn2snn.receiver_gate import CASES, SETS, validate_score
from gnn2snn.teachers.state import sha256

PLAN = "3bec38e01630f4502b7c8df14b505b82742fb32f"
PREV = Path("results/stage1/static-bias")


def valid_hash(value):
    if not isinstance(value, str) or not re.fullmatch("[0-9a-f]{64}", value):
        raise ValueError("哈希格式不符")


def archive(item):
    src = item["old"]["channel"]
    ret = {k: src[k] for k in ("accuracy", "drop", "agreement", "error", "centered_error")}
    ret.update(correct=round(10*src["accuracy"]), teacher=round(10*(src["accuracy"]+src["drop"])),
               matches=round(1000*src["agreement"]))
    validate_score(ret)
    return ret


def old_floor():
    published = [r["record"] for r in read(PREV/"published-100.json")]
    sums = dict(DC=0, DD=0)
    for cell, seed in CASES[4:]:
        p = output(PREV, "100", cell, seed)
        r = read(p)
        _, base = base_record(cell, seed)
        if (sha256(p) not in published or any(r[k] != base[k] for k in node.SCOPE)
                or r["indices_sha256"] != base["indices_sha256"]
                or r["input_sha256"] != base["input_sha256"]):
            raise ValueError("旧 DC/DD 摘要不符")
        for a, b in zip(r["rows"], base["rows"], strict=True):
            if a["cal_graph_sha256"] != b["cal_graph_sha256"] or a["c"] != b["c"]:
                raise ValueError("旧 DC/DD 校准图不符")
            for k in sums:
                sums[k] += round(10*a["metrics"][k]["accuracy"])
    if sums != dict(DC=5117, DD=5124):
        raise ValueError("旧主臂和辅助臂正确数不符")
    return sums


def metadata(r, commit, phase, cell, seed):
    json.dumps(r, allow_nan=False)
    if r["spec"] != PLAN or not re.fullmatch("[0-9a-f]{40}", commit):
        raise ValueError("03e 登记提交或执行版本不符")
    node.metadata(dict(r, spec=node.PLAN), commit, phase, cell, seed)
    h, base = base_record(cell, seed)
    old = base
    if phase == "check-gin":
        old = read(PREV/f"check-{SETS.index(cell)}.json")
    if (r["node_sha256"] != h or any(r[k] != old[k] for k in node.SCOPE)
            or (phase != "101" and r["input_sha256"] != old["input_sha256"])
            or len(r["input_sha256"]) != (8 if phase == "check-gin" else 2)):
        raise ValueError("03b 表来源、版本或输入批次不符")
    for v in r["input_sha256"]:
        valid_hash(v)
    return base, old


def save_once(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        torch.save(payload, f)
    return sha256(path)


def load_once(path, digest, device):
    if sha256(path) != digest:
        raise ValueError("服务器文件哈希不符")
    return torch.load(path, map_location=device, weights_only=True)


def signatures(plans, theta):
    if set(plans) != set(ARMS) or set(theta) != set(SITES):
        raise ValueError("锁定表不全")
    summary = {}
    for arm, entry in plans.items():
        codes, offset = entry["codes"], entry["offset"]
        validate_plan(arm, codes, theta)
        if (offset.shape != (10,) or offset.dtype != theta[SITES[0]].dtype
                or not torch.isfinite(offset).all()):
            raise ValueError("末层平移不符")
        summary[arm] = dict(codes_sha256=node.fingerprint(codes),
                            offset_sha256=node.fingerprint({"bias": offset}),
                            histogram={k: [int((codes[k] == v).sum()) for v in CODES] for k in SITES})
    return dict(theta_sha256=node.fingerprint(theta), arms=summary)


def freeze(path, plans, theta):
    meta = signatures(plans, theta)
    meta["file_sha256"] = save_once(path, plans)
    return meta


def restore(path, meta, theta):
    plans = load_once(path, meta["file_sha256"], theta[SITES[0]].device)
    if dict(signatures(plans, theta), file_sha256=sha256(path)) != meta:
        raise ValueError("逐通道阈值、档位或读出变化")
    return plans


def validate_lock(meta, width):
    for k in ("theta_sha256", "file_sha256"):
        valid_hash(meta[k])
    if set(meta["arms"]) != set(ARMS):
        raise ValueError("锁表缺臂")
    for a, r in meta["arms"].items():
        valid_hash(r["codes_sha256"])
        valid_hash(r["offset_sha256"])
        if set(r["histogram"]) != set(SITES):
            raise ValueError("直方图缺层")
        for k, bins in r["histogram"].items():
            if (len(bins) != len(CODES) or any(type(v) is not int or v < 0 for v in bins)
                    or sum(bins) != width or ((k == SITES[0] or a == "A") and bins[0] != width)):
                raise ValueError("直方图不符")


def source_table(args, cell, seed, item):
    path = args.node/"tables"/cell/f"seed{seed}"/f"c{item['c']}.pt"
    old, _ = node.restore(path, item, args.device)
    dtype = torch.double if args.phase == "check-gin" else torch.float
    theta = {k: old.tables["channel"][k].to(dtype) for k in SITES}
    return theta, old.offsets["A", "channel"]


def prerequisites(root, commit):
    checks = []
    for i, cell in enumerate(SETS):
        path = root/f"check-{i}.json"
        r = read(path)
        base, old = metadata(r, commit, "check-gin", cell, 41)
        if (r["device"] != "cpu" or r["dtype"] != "torch.float64" or r["c"] != 0
                or r["cal_graph_sha256"] != old["cal_graph_sha256"]
                or r["source"] != base["rows"][0]["locked"]["file_sha256"]
                or r["seconds"] <= 0):
            raise ValueError("双精度来源错误")
        h = r["config"]["width"]
        validate_lock(r["locked"], h)
        ver = r["comparison"]
        if set(ver["arms"]) != set(ARMS) or not 0 <= ver["teacher_max"] <= 1e-10:
            raise ValueError("双精度教师输出或四臂缺项")
        for v in ver["arms"].values():
            if (v["equal_codes"] is not True or v["equal_counts"] is not True
                    or v["positions"] != r["nodes"]*h*8 or v["cal_positions"] != r["cal_nodes"]*h*8
                    or min(v["positions"], v["cal_positions"]) <= 0
                    or any(not 0 <= v[k] <= 1e-10 for k in ("offset_max", "output_max", "cal_max", "error_diff"))
                    or v["error_diff"] != abs(v["error"]-v["independent_error"])
                    or min(v["error"], v["independent_error"]) < 0):
                raise ValueError("双精度检查不合格")
        checks.append(sha256(path))
    if set(root.glob("check-*.json")) != {root/f"check-{i}.json" for i in range(2)}:
        raise ValueError("双精度凭证不完整")
    return checks


def precision_gap(out, cell, plans, theta, arms):
    path = out/f"check-{SETS.index(cell)}.json"
    cpu = read(path)
    tables = restore(path.with_suffix(".pt"), cpu["locked"], {k: x.cpu().double() for k, x in theta.items()})
    summary = {}
    for arm, p in plans.items():
        prev = tables[arm]
        v = p["offset"].cpu().double() - prev["offset"]
        summary[arm] = dict(code_differences={k: int((p["codes"][k].cpu() != prev["codes"][k]).sum())
                                              for k in SITES},
                            offset_max=float(v.abs().max()),
                            error_delta=arms[arm]["score"]["error"]-cpu["comparison"]["arms"][arm]["error"])
    return summary
