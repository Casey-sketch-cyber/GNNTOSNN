"""03f 离线审计只读 JSON，服务器导出时逐份核验私有配对差。"""
import json
import re
import subprocess

import torch

from attribution_io import finish, output, read, start
from audit_receiver import check_layers
from output_preflight import check_preflight
from output_queue import checked
from output_records import (CPU, metadata, pair_path, prerequisites, previous)
from output_seal import sealed
from receiver_io import archive, load_once, valid_hash
from gnn2snn.config import INPUT_DIMS
from gnn2snn.convert.output_metrics import PAIRS, check_split
from gnn2snn.convert.output_search import ARMS, SITES
from gnn2snn.output_gate import CASES, SETS, assess
from gnn2snn.receiver_gate import validate_score
from gnn2snn.teachers.state import sha256


def validate_gap(item, cell, root):
    record = read(root/f"check-{SETS.index(cell)}.json")
    if set(item["gap"]) != set(ARMS):
        raise ValueError("缺少正式单精度与核验双精度差异")
    for a, v in item["gap"].items():
        cpu = record["comparison"]["arms"][a]["scores"]
        gpu = item["arms"][a]
        choices = [x["locked"]["arms"][a]["choice"] for x in (record, item)]
        if (v["choice_differences"] != sum(x != y for x, y in zip(*choices, strict=True))
                or v["offset_max"] < 0 or v["H"] != gpu["H"]-cpu["H"]
                or v["E"] != gpu["score"]["error"]-cpu["E"]
                or v["cE"] != gpu["score"]["centered_error"]-cpu["cE"]):
            raise ValueError("精度差异不符")


def validate_teacher(r, commit, phase, cell, seed, checks, selected, prior, inputs, root):
    base, _ = metadata(r, commit, phase, cell, seed)
    old = previous(cell, seed)
    if (phase not in ("100", "101") or (prior is None) != (phase == "100")
            or r["checks"] != checks or r["device"] != "cuda" or r["dtype"] != "torch.float32"
            or r["gpu"] != "NVIDIA RTX 6000D" or r["seconds"] <= 0
            or r["seal_sha256"] != sha256(root/"sealed.json")
            or r["input_sha256"] != inputs[cell]["input_sha256"]
            or r["prior_sha256"] != (sha256(output(root, "100", cell, seed)) if prior else None)
            or [v["c"] for v in r["rows"]] != [0, 1, 2]):
        raise ValueError("调试记录来源、顺序或设备错误")
    active = ARMS if phase == "100" else (*ARMS, "M")
    for item, src, old_row, locked in zip(r["rows"], base["rows"], old["rows"], selected["rows"],
                                            strict=True):
        shape, c = item["shape"], item["c"]
        if (shape["graphs"] != 1000 or shape["width"] != r["config"]["width"] or shape["classes"] != 10
                or shape["features"] != INPUT_DIMS[cell.split("/")[0]] or shape["nodes"] < 1000
                or shape["edges"] <= 0 or shape != r["rows"][0]["shape"]
                or any(type(v) is not int for v in shape.values())
                or item["seconds"] <= 0 or set(item["arms"]) != set(active)
                or item["cal_graph_sha256"] != src["cal_graph_sha256"]
                or item["source"] != src["locked"]["file_sha256"] or item["locked"] != locked["locked"]
                or item["receiver_lock"] != old_row["locked"]["file_sha256"]):
            raise ValueError("锁表、图、旧 M 或来源有误")
        valid_hash(item["pairs_sha256"])
        for result in item["arms"].values():
            check_layers(result, shape)
            if (result["measurement_seconds"] <= 0
                    or result["H"] != sum(result["layers"][k]["error"] for k in SITES)/8):
                raise ValueError("误差 H 或核算耗时不符")
            for stats in result["layers"].values():
                check_split(stats)
        if phase == "100":
            if (item["archive"] != archive(src) or item["receiver"] != old_row["arms"]["A"]["score"]
                    or shape != old_row["shape"]):
                raise ValueError("旧 A 计数或调试图有误")
            validate_score(item["legacy_offset"])
            if seed == 41 and c == 0:
                validate_gap(item, cell, root)
            elif item["gap"] is not None:
                raise ValueError("超出 CPU 核验范围")
        elif (item["locked"] != prior["rows"][c]["locked"]
              or any(item[k] is not None for k in ("archive", "receiver", "legacy_offset", "gap"))
              or "cal" in item or "offset_delta" in item):
            raise ValueError("确认批禁止重校准、重估平移或引用跨批分数")


def durations(root, phase, commit, records):
    receipt = checked(root, phase, commit)
    r = read(root/f"runtime-{phase}.json")
    if (r["commit"] != commit or r["phase"] != phase
            or r["device"] != ("cpu" if phase == CPU else "cuda")
            or phase != CPU and not 0 < r["peak_allocated"] <= r["peak_reserved"]):
        raise ValueError("执行环境或显存不符")
    d = check_preflight(root, phase, commit)["seconds"] + sum(x["seconds"] for x in records)
    if d > receipt["seconds"]:
        raise ValueError("分项耗时超过总时间")


def collect(root, commit, phase, prior=None):
    if phase not in ("100", "101") or (phase == "101") != (prior is not None):
        raise ValueError("缺少有效调试批或前序记录")
    checks = prerequisites(root, commit)
    durations(root, CPU, commit, [read(root/f"check-{i}.json") for i in (0, 1)])
    locked = sealed(root, commit, checks)
    pre = check_preflight(root, phase, commit)
    paths = [output(root, phase, cell, seed) for cell, seed in CASES]
    if set((root/phase).rglob("*.json")) != set(paths):
        raise ValueError("实验记录数量错误")
    records = []
    for index, ((cell, seed), path, sel) in enumerate(zip(CASES, paths, locked, strict=True)):
        r = read(path)
        before = prior[index] if prior else None
        validate_teacher(r, commit, phase, cell, seed, checks, sel, before, pre["inputs"], root)
        records.append(r)
    durations(root, phase, commit, records+locked if phase == "100" else records)
    return records


def pair_sums(root, phase, records):
    totals = {c: torch.zeros(1000, 5, dtype=torch.int32) for c in SETS}
    for r in records:
        for v in r["rows"]:
            path = pair_path(root, phase, r["cell"], r["seed"], v["c"])
            d = load_once(path, v["pairs_sha256"], "cpu")
            if (d.dtype != torch.int8 or d.shape != (1000, 5) or (d > 1).any() or (d < -1).any()
                    or ((d.max(1).values-d.min(1).values) > 1).any()):
                raise ValueError("逐图差值有误")
            scores = v["arms"]
            if d.sum(0).tolist() != [scores["S"]["score"]["correct"]-scores[a]["score"]["correct"]
                                     for a in PAIRS]:
                raise ValueError("单次配对差与分类计数不符")
            totals[r["cell"]] += d
    return {k: d.tolist() for k, d in totals.items()}


def publish(path, data, build):
    json.dumps(data, allow_nan=False)
    if build:
        start(path)
        finish(path, data)
    if read(path) != data:
        raise ValueError("公开记录逐项复算不符")


def manifest(root, commit, phase, records):
    hashes = {}
    for code in ([CPU, "100"] if phase == "100" else ["101"]):
        hashes.update(checked(root, code, commit)["files"])
        path = root/f"queue-{code}.json"
        hashes[path.name] = sha256(path)
    if phase == "101":
        hashes["published-100.json"] = sha256(root/"published-100.json")
    for prefix in ("paired", "gate"):
        path = root/f"{prefix}-{phase}.json"
        hashes[path.name] = sha256(path)
    return dict(commit=commit, files=hashes, tables=[[x["locked"] for x in r["rows"]] for r in records])


def public(root, commit, phase, *, build=False):
    prior = None
    if phase == "101":
        prior, first = public(root, commit, "100")
        if not first["trigger"]:
            raise ValueError("首批未通过，禁止确认")
    records = collect(root, commit, phase, prior)
    path = root/f"paired-{phase}.json"
    if build:
        publish(path, pair_sums(root, phase, records), True)
    gate = dict(assess(records, phase, read(path)), commit=commit)
    publish(root/f"gate-{phase}.json", gate, build)
    publish(root/f"published-{phase}.json", manifest(root, commit, phase, records), build)
    return records, gate


def release(root, commit, publication):
    """需有已推送的首批清单所在提交，不能将同一份本地清单另存后解锁。"""
    records, gate = public(root, commit, "100")
    if not gate["trigger"] or not re.fullmatch("[0-9a-f]{40}", publication or ""):
        raise ValueError("首批未全过或发布提交缺失")
    ref = "refs/remotes/public/03f-100"
    if subprocess.check_output(["git", "rev-parse", ref], text=True).strip() != publication:
        raise ValueError("首批发布版本不符")
    subprocess.run(["git", "merge-base", "--is-ancestor", commit, publication], check=True)
    name = "published-100.json"
    for path in [name, *read(root/name)["files"]]:
        obj = publication+":results/stage1/output-calibration/"+path
        if subprocess.check_output(["git", "show", obj]) != (root/path).read_bytes():
            raise ValueError("首批清单或原始记录与已发布版本不同")
    return records
