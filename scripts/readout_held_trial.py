"""04o 一次前向预演。只在独立目录运行，图、标签、权重、拟合系数均为合成量。"""
import time

import numpy as np
import torch

from batch_packed import synthetic
from direct_export import read
from gin_dose_data import subset
from gin_inputs import packed
from gin_noise import require
from gin_study import content_hash
from gnn2snn.teachers.state import seed_all
from readout_held import N, persist, pulse_mode, score_cache, verify_result
from readout_model import Run, build
from readout_probe import load_arrays, pack
from readout_probe_audit import WIDTHS
from readout_ridge import fingerprint

TRIAL_DIR = "evaluation-trial"


def scenarios(card):
    return [Run(tag, 0, 0, 1111+card) for tag in ("IO", "IL", "RO")]


def artificial(card):
    w = subset(packed(synthetic(N+2, 57111+card)), torch.arange(2, N+2))
    w.y.copy_(torch.arange(N) % 10)
    return w


def coefficients(mode):
    if mode == "plain":
        return None, None
    if mode == "center":
        return dict(m0mean=np.zeros(146), matrix=np.ones((146, 10))), {}
    arrays, solver = {}, {}
    for key, d in WIDTHS.items():
        state = dict(mean=np.zeros(d), rate=np.full(10, .1), scale=np.ones(d),
                     weights=np.random.default_rng(57000+d).standard_normal((d, 10)))
        solver[key] = dict(fingerprint=fingerprint(state))
        pack(arrays, key, state)
    return arrays, dict(ridge=solver)


def rehearse(folder, job, commit, data, device, lib):
    require(folder.name == TRIAL_DIR and len(data) == N, "合成前向位置错误")
    start = time.time_ns()
    seed_all(job.seed)
    model = build(job, job.config()).eval().to(device)
    marker = dict(key=job.key, commit=commit, synthetic=True, start_ns=start)
    persist(folder, job, model, marker, data, device, lib)
    ack = read(folder/"captured"/(job.key+".json"))
    cache = load_arrays(folder/"raw"/(job.key+".npz"), ack["raw"])
    mode = pulse_mode(job)
    result = score_cache(mode, cache, *coefficients(mode))
    verify_result(job, result, int(data.edge.shape[1]))
    return dict(key=job.key, mode=mode, rows=ack["rows"], hash=content_hash(result),
                start_ns=start, done_ns=time.time_ns())


def validate(rows, commit):
    require(len(rows) == 2, "合成留出缺卡")
    for card, record in enumerate(rows):
        require(record["synthetic"] is True and record["card"] == card and record["commit"] == commit
                and len(record["cases"]) == 3 and 0 < record["peak_bytes"] < 64*2**30,
                "合成留出环境不符")
        prev = 0
        for expected, case in zip(scenarios(card), record["cases"], strict=True):
            require(case["key"] == expected.key and case["mode"] == pulse_mode(expected)
                    and case["rows"] == N and len(case["hash"]) == 64
                    and prev < case["start_ns"] < case["done_ns"], "合成前向或计分未完成")
            prev = case["done_ns"]
