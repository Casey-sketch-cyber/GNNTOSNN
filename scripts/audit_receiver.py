"""03e 逐层完整性审计、公开清单、受限重放。离线复算只读 JSON。"""
import torch

from attribution_io import finish, output, read, start
from receiver_io import (archive, load_once, metadata, old_floor, prerequisites, valid_hash,
                         validate_lock)
from receiver_queue import LIMIT, receipt
from receiver_timing import private_path
from gnn2snn.config import INPUT_DIMS
from gnn2snn.convert.receiver_metrics import operations, ratios
from gnn2snn.convert.receiver_timing import ARMS, SITES
from gnn2snn.receiver_gate import CASES, SETS, assess, intervals, validate_score
from gnn2snn.teachers.state import sha256


def check_layers(result, shape):
    layers = result["layers"]
    if (set(layers) != set(SITES) or result["ops"] != operations(layers, shape)
            or result["forward_seconds"] <= 0):
        raise ValueError("层、时间或运算数不符")
    validate_score(result["score"])
    for layer in layers.values():
        n = layer["positions"]
        for k in ("positions", "events", "outgoing", "over", "under", "near_zero", "near_theta",
                  "boundary", "over_disagree", "under_disagree", "final_sse",
                  *(f"prefix{i}_sse16" for i in range(1, 5))):
            if type(layer[k]) is not int or layer[k] < 0:
                raise ValueError("非整数或负计数")
        if (n != shape["nodes"]*shape["width"] or layer["events"] > 4*n
                or layer["outgoing"] > 4*shape["edges"]*shape["width"]
                or layer["over"]+layer["under"] > n or layer["final_sse"] > 16*n
                or not layer["over"]+layer["under"] <= layer["final_sse"] <= 16*(layer["over"]+layer["under"])
                or layer["prefix4_sse16"] != 16*layer["final_sse"]
                or any(layer[f"prefix{t}_sse16"] > 16*t*t*n for t in range(1, 5))
                or not 0 <= layer["max_scaled"] <= 1 or layer["max_abs"] < 0
                or layer["over_disagree"] > layer["near_zero"]
                or layer["under_disagree"] > layer["near_theta"]
                or not max(layer["near_zero"], layer["near_theta"]) <= layer["boundary"] <= n
                or layer["boundary"] > layer["near_zero"] + layer["near_theta"]
                or min(layer["over_energy"], layer["under_energy"], layer["error_energy"]) < 0
                or any(layer[k] != val for k, val in ratios(layer).items())):
            raise ValueError("层读数、守恒或分母不符")


def check_cal(cal, width):
    if cal["teacher_seconds"] <= 0 or cal["nodes"] < 256 or set(cal["arms"]) != set(ARMS):
        raise ValueError("校准图或时间错误")
    unit = cal["nodes"]*width*4
    for a, v in cal["arms"].items():
        m = 0 if a == "A" else 49
        if (v["candidates"] != m or v["candidate_steps"] != m*unit or v["readout_steps"] != 8*unit
                or v["propagation_steps"] != (0 if a == "A" else 8*unit)
                or min(v["readout_seconds"], v["search_seconds"]) < 0):
            raise ValueError("校准开销与登记不符")


def validate_teacher(r, commit, phase, cell, seed, checks, prior):
    base, _ = metadata(r, commit, phase, cell, seed)
    if (r["checks"] != checks or r["device"] != "cuda" or r["dtype"] != "torch.float32"
            or r["gpu"] != "NVIDIA RTX 6000D" or r["seconds"] <= 0
            or [v["c"] for v in r["rows"]] != [0, 1, 2] or r["model"] != "gin"):
        raise ValueError("前置凭证或教师范围不符")
    width = r["config"]["width"]
    for item, ref in zip(r["rows"], base["rows"], strict=True):
        c = item["c"]
        shape = item["shape"]
        if (shape["graphs"] != 1000 or shape["width"] != width or shape["classes"] != 10
                or shape["features"] != INPUT_DIMS[cell.split("/")[0]] or shape["nodes"] < 1000
                or shape["edges"] <= 0 or shape != r["rows"][0]["shape"]
                or any(type(v) is not int for v in shape.values())
                or item["seconds"] <= 0 or set(item["arms"]) != set(ARMS)
                or item["cal_graph_sha256"] != ref["cal_graph_sha256"] or item["q"] != ref["q"]
                or item["source_channel"] != ref["locked"]["old"]["channel"]
                or item["source"] != ref["locked"]["file_sha256"]):
            raise ValueError("执行图、阈值和读出来源不符")
        valid_hash(item["pairs_sha256"])
        validate_lock(item["locked"], width)
        for result in item["arms"].values():
            check_layers(result, shape)
        if phase == "100":
            if (item["archive"] != archive(ref) or item["offset_delta"] < 0
                    or r["prior_sha256"] is not None or prior is not None):
                raise ValueError("旧 A 得分被替换")
            validate_score(item["legacy_offset"])
            check_cal(item["cal"], width)
            if seed == 41 and c == 0:
                gap = item["gap"]
                if set(gap) != set(ARMS):
                    raise ValueError("单精度差异缺项")
                for v in gap.values():
                    if (set(v["code_differences"]) != set(SITES) or v["offset_max"] < 0
                            or any(not 0 <= t <= width for t in v["code_differences"].values())):
                        raise ValueError("选档差异异常")
            elif item["gap"] is not None:
                raise ValueError("超出 CPU 检查范围")
        elif (phase != "101" or not prior or item["locked"] != prior["rows"][c]["locked"]
              or any(item[k] is not None for k in ("archive", "legacy_offset", "offset_delta", "cal", "gap"))):
            raise ValueError("确认批只能重放原锁表")


def collect(root, commit, phase, previous=None):
    if phase not in ("100", "101") or (phase == "101") != (previous is not None):
        raise ValueError("批次或前置记录缺失")
    checks = prerequisites(root, commit)
    used = 0
    for k in ("check-gin", "100", "101")[:3 if previous else 2]:
        r = receipt(root, k)
        if r["commit"] != commit or (k != "check-gin" and r["allowance"] != LIMIT-used):
            raise ValueError("计时或执行版本不符")
        if k != "check-gin":
            used += r["seconds"]
    if used > LIMIT:
        raise ValueError("超出单卡预算")
    paths = [output(root, phase, cell, seed) for cell, seed in CASES]
    if set((root/phase).rglob("*.json")) != set(paths):
        raise ValueError("教师文件范围不符")
    records = []
    for i, ((cell, seed), p) in enumerate(zip(CASES, paths, strict=True)):
        rec = read(p)
        prior = previous[i] if previous else None
        validate_teacher(rec, commit, phase, cell, seed, checks, prior)
        if previous and rec["prior_sha256"] != sha256(output(root, "100", cell, seed)):
            raise ValueError("重放来源改变")
        records.append(rec)
    gate = assess(records, phase)
    if len({tuple(r["input_sha256"]) for r in records[:4]}) != 1 or len(
            {tuple(r["input_sha256"]) for r in records[4:]}) != 1:
        raise ValueError("同图教师输入不一致")
    return records, gate


def pair_sums(root, phase, records):
    result = {k: torch.zeros((1000, 3), dtype=torch.int32) for k in SETS}
    for r in records:
        for item in r["rows"]:
            path = private_path(root, phase, r["cell"], r["seed"], item["c"])
            d = load_once(path, item["pairs_sha256"], "cpu")
            if d.dtype != torch.int8 or d.shape != (1000, 3) or (d < -1).any() or (d > 1).any():
                raise ValueError("逐图配对差不符")
            v = item["arms"]
            if d.sum(0).tolist() != [v["J"]["score"]["correct"]-v[k]["score"]["correct"] for k in "AMR"]:
                raise ValueError("单次配对结果不符")
            result[r["cell"]] += d
    return {k: v.tolist() for k, v in result.items()}


def manifest(root, phase, records):
    meta = [root/f"check-{i}.json" for i in range(2)] + [root/f"queue-{s}.json" for s in ("check-gin", phase)]
    meta += [root/f"paired-{phase}.json", root/f"gate-{phase}.json"]
    if phase == "101":
        meta.append(root/"published-100.json")
    paths = [output(root, phase, cell, seed) for cell, seed in CASES]
    return dict(files={p.relative_to(root).as_posix(): sha256(p) for p in meta+paths},
                tables=[[item["locked"] for item in r["rows"]] for r in records])


def public(root, commit, phase, *, build=False, previous=None):
    records, gate = collect(root, commit, phase, previous)
    gate["prior_correct"] = old_floor() if phase == "100" else None
    p = root/f"paired-{phase}.json"
    if build:
        start(p)
        finish(p, pair_sums(root, phase, records))
    ds = read(p)
    if set(ds) != set(SETS):
        raise ValueError("配对差摘要不完整")
    gate["intervals"] = {k: intervals(v, gate["scores"][k]["total"]) for k, v in ds.items()}
    gate["phase"], gate["commit"] = phase, commit
    for name, data in (("gate", gate), ("published", None)):
        dest = root/f"{name}-{phase}.json"
        if data is None:
            data = manifest(root, phase, records)
        if build:
            start(dest)
            finish(dest, data)
        if read(dest) != data:
            raise ValueError("逐项核对发布结果失败")
    return records, gate


def release(root, commit, published):
    records, gate = public(root, commit, "100")
    if (not gate["trigger"] or not published or published.resolve() == (root/"published-100.json").resolve()
            or sha256(published) != sha256(root/"published-100.json")):
        raise ValueError("首批未过或缺少已公开的不可变清单")
    return records
