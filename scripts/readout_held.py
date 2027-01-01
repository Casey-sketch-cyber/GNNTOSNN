"""04o 留出阶段。先持久化一遍前向的图级结果，再只读该缓存作 CPU 计分。"""
import time

import numpy as np
import torch

import direct_guard as guard
from direct_export import read
from gin_dose_train import restore
from gin_inputs import digest
from gin_mech_probe import packed_bits, unpack_bits
from gin_noise import require
from gin_study import content_hash
from readout_features import extract
from readout_model import build
from readout_probe import (TRAIN, activity, center_record, family, load_arrays, save_arrays, unpack)
from readout_probe_audit import validate_activity, validate_center
from readout_ridge import LINEAR, NEIGHBOR, design, fingerprint, hits

N = 5000


def pulse_mode(job):
    require(job.stage == "confirm" and family(job) != "old", "禁止给非确认模型评分")
    return family(job)


def start_record(row, job, mark, at):
    return dict(key=job.key, seed=job.seed, card=(job.seed-1) % 2, capture=pulse_mode(job),
                commit=mark["commit"], joint=mark["joint"], training=content_hash(row),
                weights=row["weights_sha256"], best=row["selected_epoch"], start_ns=at)


def capture(fit, folder, job, reg, mark, data, device, lib):
    card = (job.seed-1) % 2
    mode = pulse_mode(job)
    require(job.key in reg["jobs"] and reg["commit"] == TRAIN and len(data) == N
            and not (folder/"failed").exists(), "清单变化或异常中断")
    opening = folder/"opened"/(job.key+".json")
    path = folder/"raw"/(job.key+".npz")
    require(not path.exists() and not opening.exists(), "已开始过，不得重复评估")
    row, net, _ = restore(fit, job, reg, device, card, builder=build)
    start = start_record(row, job, mark, time.time_ns())
    persist(folder, job, net, start, data, device, lib)


def persist(folder, job, net, start, data, device, lib):
    mode = pulse_mode(job)
    path = folder/"raw"/(job.key+".npz")
    guard.write_record(folder/"opened"/(job.key+".json"), start)
    cache = extract(net, data, device, job.seed, "W", mode, lib if mode == "sync" else None, 4)
    checksum = save_arrays(path, cache)
    require(np.array_equal(np.bincount(cache["label"]), np.full(10, 500)), "W 类计数错误")
    item = dict(**start, rows=len(cache["label"]), raw=checksum,
                labels=digest(torch.from_numpy(cache["label"])), done_ns=time.time_ns())
    guard.write_record(folder/"captured"/(job.key+".json"), item)


def pack_correct(h):
    require(h.shape == (N,) and h.dtype == np.bool_, "W 位图维度错误")
    return dict(bitmap=packed_bits(h), correct=int(h.sum()))


def score_cache(mode, cache, params, report):
    y = cache["label"]
    require(y.shape == (N,) and y.dtype == np.int64 and cache["logits"].shape == (N, 10)
            and np.array_equal(np.bincount(y), np.full(10, 500)), "W 缓存形状错误")
    item = {"network": pack_correct(cache["logits"].argmax(1) == y)}
    expected = {"logits", "label"}
    if mode == "center":
        expected.add("m0")
        require(cache["m0"].shape == (N, 146), "连续项形状变化")
        item["fixed_w"] = center_record(cache, params["m0mean"], params["matrix"])
    elif mode == "sync":
        expected.update(("counts", "edge", "means"))
        require(cache["counts"].shape == (N, 4, 5), "活动计数形状变化")
        item["activity"] = activity(cache)
        item["ridge"] = {}
        for name in LINEAR+NEIGHBOR:
            estimator = unpack(params, name)
            require(fingerprint(estimator) == report["ridge"][name]["fingerprint"],
                    "探针与拟合不符")
            item["ridge"][name] = pack_correct(hits(estimator, design(cache, name), y))
    else:
        require(mode == "plain" and params is None and report is None, "未许可的读出")
    require(set(cache) == expected, "缓存字段缺漏或多余")
    return item


def score(folder, probes, job, lock):
    mode = pulse_mode(job)
    raw = read(folder/"captured"/(job.key+".json"))
    require(not (folder/"scores"/(job.key+".json")).exists()
            and not (folder/"scoring"/(job.key+".json")).exists(), "已开始过计分")
    require(raw["joint"] == lock["joint"] and raw["commit"] == lock["commit"]
            and raw["key"] == job.key and raw["capture"] == mode, "缓存与联合冻结不符")
    receipt = dict(key=job.key, captured=content_hash(raw), seal=content_hash(lock), ns=time.time_ns())
    guard.write_record(folder/"scoring"/(job.key+".json"), receipt)
    cache = load_arrays(folder/"raw"/(job.key+".npz"), raw["raw"])
    require(raw["labels"] == digest(torch.from_numpy(cache["label"])), "留出标签顺序不同")
    params = report = None
    if mode != "plain":
        report = read(probes/"reports"/(job.key+".json"))
        params = load_arrays(probes/"parameters"/(job.key+".npz"), report["parameters_sha256"])
        require(fingerprint(params) == report["arrays"], "探针参数错误")
    result = score_cache(mode, cache, params, report)
    guard.write_record(folder/"scores"/(job.key+".json"),
                       dict(**receipt, result=result, done_ns=time.time_ns()))


def verify_bitmap(row):
    require(set(row) == {"bitmap", "correct"} and type(row["correct"]) is int
            and int(unpack_bits(row["bitmap"]).sum()) == row["correct"], "位图或计数不符")


def verify_result(job, result, edges):
    mode = pulse_mode(job)
    verify_bitmap(result["network"])
    keys = {"network"}
    if mode == "sync":
        keys.update(("ridge", "activity"))
        validate_activity(result["activity"], edges)
        require(set(result["ridge"]) == set(LINEAR+NEIGHBOR), "读出探针对照遗漏")
        for row in result["ridge"].values():
            verify_bitmap(row)
    if mode == "center":
        keys.add("fixed_w")
        validate_center(result["fixed_w"], result["network"]["correct"])
    require(set(result) == keys, "留出结果含额外字段")
