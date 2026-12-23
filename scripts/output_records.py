"""03f 公开摘要、参数文件与来源约束。每个私有文件只能新建，不能覆盖。"""
import json
from pathlib import Path

import torch

import if_threshold_io as node
import receiver_io as old
from attribution_io import output, read
from pool_threshold_io import base_record
from gnn2snn.convert.output_search import (ARMS, METRICS, SITES, check_choice, materialize,
                                           replay)
from gnn2snn.output_gate import CASES, OLD, SETS
from gnn2snn.teachers.state import sha256

PLAN = "18ed42c018e754e5a9f7cb7609abc03e1ee1505b"
PREV = Path("results/stage1/receiver-timing")
MANIFEST = "cf776bb6eb81c3a69cb3c2e744814b9644fb57e1abb48cdbc75e8a63622336bc"
CPU = "check-gin"


def previous(cell, seed):
    manifest = PREV/"published-100.json"
    if sha256(manifest) != MANIFEST:
        raise ValueError("03e 已公开清单被改变")
    records = read(manifest)
    i = CASES.index((cell, seed))
    path = output(PREV, "100", cell, seed)
    if sha256(path) != records["files"][path.relative_to(PREV).as_posix()]:
        raise ValueError("03e 记录来源不符")
    r = read(path)
    base, _ = old.metadata(r, "94511ec74158475c2fb87e7ee05999d31d811392", "100", cell, seed)
    if [item["locked"] for item in r["rows"]] != records["tables"][i]:
        raise ValueError("03e 的 M 来源不符")
    for j, (item, b) in enumerate(zip(r["rows"], base["rows"], strict=True)):
        if (item["c"] != j or item["cal_graph_sha256"] != b["cal_graph_sha256"]
                or item["source"] != b["locked"]["file_sha256"]):
            raise ValueError("旧阈值或校准图不符")
    return r


def sources():
    totals = dict.fromkeys(SETS, 0)
    refs = []
    for cell, seed in CASES:
        r = previous(cell, seed)
        base, _ = base_record(cell, seed)
        totals[cell] += sum(x["arms"]["M"]["score"]["correct"] for x in r["rows"])
        refs.append(dict(cell=cell, seed=seed, weights=r["weights_sha256"],
                         config=r["config_sha256"], node=base,
                         receiver=sha256(output(PREV, "100", cell, seed)),
                         tables=[x["locked"]["file_sha256"] for x in r["rows"]]))
    if totals != OLD:
        raise ValueError("03e 两组 M 计数不符")
    return refs


def metadata(r, commit, phase, cell, seed):
    if r["spec"] != PLAN or r["model"] != "gin":
        raise ValueError("03f 登记或模型不符")
    return old.metadata(dict(r, spec=old.PLAN), commit, phase, cell, seed)


def table_path(root, cell, seed, c):
    return root/"tables"/cell/f"seed{seed}"/f"c{c}.pt"


def pair_path(root, phase, cell, seed, c):
    return root/"pairs"/phase/cell/f"seed{seed}"/f"c{c}.pt"


def historical(args, cell, seed, item, theta):
    path = table_path(args.receiver, cell, seed, item["c"])
    return old.restore(path, item["locked"], theta)["M"]


def signatures(plans, base):
    if set(plans) != set(ARMS) or set(base) != set(SITES):
        raise ValueError("锁表缺项")
    summary = {}
    for arm, p in plans.items():
        if set(p) != {"choice", "offset"}:
            raise ValueError("锁表字段错误")
        choice, b = p["choice"], p["offset"]
        check_choice(arm, choice)
        if (b.shape != (10,) or b.dtype != base[SITES[0]].dtype or not torch.isfinite(b).all()):
            raise ValueError("平移无效")
        theta, codes = materialize(base, choice)
        summary[arm] = dict(choice=[list(x) for x in choice],
                            theta_sha256=node.fingerprint(theta), codes_sha256=node.fingerprint(codes),
                            offset_sha256=node.fingerprint({"bias": b}),
                            offset_l2=float(b.cpu().double().norm()), offset_max=float(b.abs().max()),
                            scale_edge=sum(a in (5, 6) for a, _ in choice),
                            timing_edge=sum(abs(t) == 4 for _, t in choice),
                            floored=sum(int((t == .001).sum()) for t in theta.values()))
    return dict(base_sha256=node.fingerprint(base), arms=summary)


def freeze(path, plans, base):
    summary = signatures(plans, base)
    summary["file_sha256"] = old.save_once(path, plans)
    return summary


def restore(path, lock, base):
    plans = old.load_once(path, lock["file_sha256"], base[SITES[0]].device)
    if dict(signatures(plans, base), file_sha256=sha256(path)) != lock:
        raise ValueError("阈值、选档或平移摘要不符")
    return plans


def check_cal(cal, lock, width):
    json.dumps([cal, lock], allow_nan=False)
    old.valid_hash(lock["file_sha256"])
    old.valid_hash(lock["base_sha256"])
    if (set(lock["arms"]) != set(ARMS) or set(cal["arms"]) != set(ARMS)
            or cal["teacher_seconds"] <= 0 or cal["nodes"] < 256):
        raise ValueError("锁表、耗时或校准图有误")
    for a in ARMS:
        item, record = lock["arms"][a], cal["arms"][a]
        for key in ("theta_sha256", "codes_sha256", "offset_sha256"):
            old.valid_hash(item[key])
        choice = item["choice"]
        check_choice(a, choice)
        if (record["seconds"] <= 0 or [list(p) for p in replay(a, record)] != choice
                or a == "A" and lock["base_sha256"] != item["theta_sha256"]
                or item["scale_edge"] != sum(k in (5, 6) for k, _ in choice)
                or item["timing_edge"] != sum(abs(t) == 4 for _, t in choice)
                or not 0 <= item["floored"] <= 8*width
                or not 0 <= item["offset_max"] <= item["offset_l2"]):
            raise ValueError("选档、平移、目标轨迹或耗时有误")


def maximum(x, y):
    if set(x) != set(METRICS) or set(y) != set(METRICS) or min(*x.values(), *y.values()) < 0:
        raise ValueError("复算目标缺项或为负")
    return max(abs(x[k]-y[k]) for k in METRICS)


def check_comparison(ver, lock, width):
    json.dumps([ver, lock], allow_nan=False)
    if (ver["graphs"] != 1000 or ver["nodes"] < 1000 or set(ver["arms"]) != set(ARMS)
            or not 0 <= ver["teacher_max"] <= 1e-10
            or ver["cal"]["nodes"] != ver["reference"]["nodes"]):
        raise ValueError("教师、样本或双路覆盖不符")
    for key in ("cal", "reference"):
        check_cal(ver[key], lock, width)
    for a, row in ver["arms"].items():
        left, right = [ver[k]["arms"][a] for k in ("cal", "reference")]
        diff = max((abs(x-y) for x, y in zip(left["costs"], right["costs"], strict=True)), default=0.)
        if (left["moves"] != right["moves"] or row["trajectory_max"] != diff
                or row["equal_counts"] is not True or row["equal_tables"] is not True
                or row["cal_positions"] != 8*width*ver["cal"]["nodes"]
                or row["positions"] != 8*width*ver["nodes"]
                or row["cal_score_max"] != maximum(left["scores"], right["scores"])
                or row["score_max"] != maximum(row["scores"], row["independent_scores"])
                or any(not 0 <= row[k] <= 1e-10 for k in (
                    "cal_score_max", "offset_max", "cal_max", "output_max", "score_max", "trajectory_max"))):
            raise ValueError("候选、锁表或发放的双精度核验不合格")


def prerequisites(root, commit):
    checks = []
    for index, cell in enumerate(SETS):
        path = root/f"check-{index}.json"
        r = read(path)
        base, prior = metadata(r, commit, CPU, cell, 41)
        ver = r["comparison"]
        past = PREV/path.name
        if (sha256(PREV/"published-100.json") != MANIFEST
                or sha256(past) != read(PREV/"published-100.json")["files"][path.name]):
            raise ValueError("旧核验批来源不符")
        shape = read(past)
        if (r["device"] != "cpu" or r["dtype"] != "torch.float64" or r["c"] != 0
                or r["cal_graph_sha256"] != prior["cal_graph_sha256"]
                or r["source"] != base["rows"][0]["locked"]["file_sha256"] or r["seconds"] <= 0
                or ver["nodes"] != shape["nodes"] or ver["cal"]["nodes"] != shape["cal_nodes"]):
            raise ValueError("CPU 核验输入或来源不符")
        check_comparison(ver, r["locked"], r["config"]["width"])
        checks.append(sha256(path))
    if set(root.glob("check-*.json")) != {root/f"check-{i}.json" for i in range(2)}:
        raise ValueError("CPU 凭证不齐")
    return checks
