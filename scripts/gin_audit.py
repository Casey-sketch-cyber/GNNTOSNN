"""04e 训练封存与结果审计。公共归档检查只读 JSON，服务器另核对各项权重。"""
from dataclasses import asdict
import hashlib
import math
import re

import numpy as np

from direct_export import read
from gin_fair import schedule, score_reader, selection
from gin_learn import read_row
from gin_study import (ARMS, PLAN, RESULTS, content_hash, control, family,
                       matrix, panel)
from gnn2snn.teachers.state import sha256

TRAIN = "0c1dba6f5d34e3c583bd4c825ce4a3b505fcd01b"
PREVIOUS = "4e25d3b961d99dd15553343058bd2979c4f02965"


def inventory(root, verify_model=None):
    """从开发候选复算取舍，不能根据确认分数或目录中已有的结果反推矩阵。"""
    score = score_reader(root, TRAIN)
    chosen = selection(score)
    groups, expected, tests = {}, {}, {}
    for arm in ARMS:
        development = schedule(arm, "screen", score) + schedule(arm, "final", score)
        expected.update((j.key, j) for j in development)
        groups[arm] = {}
        for label, members in panel(arm, chosen, True).items():
            groups[arm][label] = [j.key for j in members]
            tests.update((j.key, j) for j in members)
    expected.update(tests)
    rows, inits, counts, streams = {}, {}, {}, {}
    paths = {root / "training" / (key + ".json") for key in expected}
    if set((root / "training").iterdir()) != paths:
        raise ValueError("训练记录缺少、多余或写入未结束")
    files, weights = {}, set()
    for key, job in sorted(expected.items()):
        row = read_row(root, job, TRAIN)
        if row["versions"] != read(RESULTS / "inputs.json")["versions"]:
            raise ValueError("版本不一致")
        if (not re.fullmatch("[0-9a-f]{64}", row["weights_sha256"])
                or row["weights_sha256"] in weights):
            raise ValueError("权重摘要格式错误或不同训练共用了同一权重")
        weights.add(row["weights_sha256"])
        fam = family(job.arm)
        pair = (fam, job.seed)
        if (inits.setdefault(pair, row["init"]) != row["init"]
                or counts.setdefault(fam, row["parameters"]) != row["parameters"]):
            raise ValueError("初始参数或同骨架可训练参数量不同")
        if (len(row["shuffle"]) != row["epochs"] or any(
                streams.setdefault((pair, i), value) != value
                for i, value in enumerate(row["shuffle"]))):
            raise ValueError("逐轮采样器状态不符")
        if verify_model is not None:
            verify_model(job, row)
        files[key] = sha256(root / "training" / (key + ".json"))
        rows[key] = row

    clocks = {}
    for arm in ARMS:
        path = root / "timing" / f"{arm}.json"
        x = read(path)
        if (x["commit"] != TRAIN or x["arm"] != arm or x["seed"] != 799
                or x["control"] != control(arm) or len(x["seconds"]) != 4
                or x["card"] not in (0, 1) or x["peak_bytes"] <= 0
                or any(not math.isfinite(t) or t <= 0 for t in x["seconds"])
                or not math.isclose(x["nominal_seconds"], sum(x["seconds"][1:])/3)):
            raise ValueError("计时的模型、轮数或成本不符")
        clocks[arm] = sha256(path)
    manifest = dict(training_commit=TRAIN, plan=hashlib.sha256(PLAN.read_bytes().replace(b'\r\n', b'\n')).hexdigest(), matrix=content_hash(matrix()),
                    files=files, clocks=clocks, selected=chosen, groups=groups,
                    tests={k: asdict(j) for k, j in sorted(tests.items())}, parameters=counts)
    return manifest, rows, tests


def check_freeze(root, manifest, commit):
    seal = read(root / "freeze.json")
    if seal != {"commit": commit, "manifest": manifest}:
        raise ValueError("训练记录或评测版本与封存不符")
    return sha256(root / "freeze.json")


def claim(job, row, seal, commit):
    return dict(key=job.key, training_commit=TRAIN, evaluation_commit=commit,
                seal_sha256=seal, weights_sha256=row["weights_sha256"])


def check_test(item, expected):
    if any(item.get(k) != v for k, v in expected.items()):
        raise ValueError("评测与封存的权重不符")
    if (item.get("test_evaluations") != 1 or item.get("n") != 10000
            or not re.fullmatch("[0-9a-f]{64}", item["order_hash"])
            or not re.fullmatch("[0-9a-f]{2500}", item["correct_bits"])
            or not math.isfinite(item["loss"]) or item["loss"] < 0
            or not math.isfinite(item["seconds"]) or item["seconds"] <= 0):
        raise ValueError("评测次数、逐图证据或耗时有误")
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(item["correct_bits"]), dtype=np.uint8))
    if int(bits.sum()) != item["correct"] or item["correct"]/100 != item["accuracy"]:
        raise ValueError("逐图正确数与测试分数不符")
    return bits


def audit_tests(root, tests, rows, seal, commit):
    if set((root / "evaluation").iterdir()) != {root / "evaluation" / k for k in tests}:
        raise ValueError("测试记录缺少或多出")
    order, results, hashes = set(), {}, {}
    for key, job in sorted(tests.items()):
        place = root / "evaluation" / key
        if {f.name for f in place.iterdir()} != {"claim.json", "report.json"}:
            raise ValueError("测试未完成或缺少凭据")
        proof = claim(job, rows[key], seal, commit)
        if read(place / "claim.json") != proof:
            raise ValueError("凭据不匹配")
        report = read(place / "report.json")
        results[key] = check_test(report, proof)
        order.add(report["order_hash"])
        hashes[key] = sha256(place / "report.json")
    if len(order) != 1:
        raise ValueError("测试集标签顺序不一致")
    return results, hashes
