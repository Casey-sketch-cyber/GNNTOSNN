"""04o 模拟训练、探针登记、实际写入和整体验证。只用公开摘要和合成数据。"""
from copy import deepcopy
import sys
import time

import numpy as np
import pytest
import torch
from conftest import ROOT
from test_readout_receipts import save, simulate

sys.path.insert(0, str(ROOT/"scripts"))

import readout_audit as trained
import readout_probe as probe
import readout_probe_audit as audit
from direct_export import read
from gin_noise_sources import lf
from gin_study import content_hash
from if_scale_model import Run as Old
from readout_data import OLD_REG
from readout_model import LOCK, PLANS, Run
from readout_ridge import GRID, LINEAR, NEIGHBOR, fingerprint
from readout_trial import NEW_CASES, validate_tests

PROBE = "b"*40


def ready_record():
    tests = []
    for card in (0, 1):
        lanes = []
        for i in range(4):
            seed = 1111+card+2*i
            rows = [dict(job=Run(t, p, w, seed).key, count=129, error=0.,
                         checks=3 if t == "IO" else 0) for t, p, w, _ in NEW_CASES]
            heads = [dict(job=Old("gcn-"+a, seed-100).key, summaries=[
                dict(epochs=2, seed=seed-100, train=42, val=5)]*(2 if a == "A" else 1))
                     for a in ("A", "P", "C")]
            ridge = dict(shape=[30000, 4234], solve=1, seconds=2, correct=[300]*len(GRID),
                         selected=10., features=4234, used=4234, train=42)
            ridge["tested"] = list(LINEAR+(NEIGHBOR if card == 0 else ())) if i == 0 else []
            lanes.append(dict(index=i, card=card, seed=seed, rows=rows, heads=heads, ridge=ridge,
                              peak=123, available=100000, rss=432, start_ns=19000, done_ns=19300))
        tests.append(dict(commit=PROBE, card=card, lanes=lanes))
    return dict(commit=PROBE, tests=tests, peak_sum=validate_tests(tests, PROBE, 100000),
                available=100000, compiled="e"*64, code="d"*64, done_ns=19400)


def synthetic_ridge(job, r, v, arrays):
    reg = dict(inner=dict(seed=47028, learn="4"*64, select="5"*64), ridge={})
    for name in LINEAR+(NEIGHBOR if probe.family(job) == "sync" else ()):
        d = audit.WIDTHS[name]
        state = dict(mean=np.zeros(d), scale=np.ones(d), rate=np.full(10, .1),
                     weights=np.zeros((d, 10)))
        probe.pack(arrays, name, state)
        reg["ridge"][name] = dict(train=18000, val=3000, features=d, used=d,
                                  penalties=list(GRID), correct=[1410]*len(GRID),
                                  selected=10., boundary=True, fingerprint=fingerprint(state))
    if probe.family(job) == "old":
        arrays["m0mean"] = np.zeros(146)
        reg["fixed_v"] = dict(before=3000, after=2980, gain=2, loss=22, changed=24)
    return reg


def fake_refit(job, *args):
    return (dict(epochs=40, lr=.004, batch=128, train=18000, val=3000, parameters=13765,
                 initial="a"*64, trained="e"*64, shuffle="d"*64, seed=job.seed, loss=[1.]*40),
            {"0.bias": np.ones(73)})


def fake_restore(base, job, *args, **kwargs):
    # 旧实验只读仓库内公开的回执，没有模型文件。
    model = torch.nn.Module()
    model.head = torch.nn.Linear(146, 10)
    model.counts = read(base/"reload"/(job.key+".json"))
    model.eval()
    return read(base/"training"/(job.key+".json")), model, model.state_dict()


def fake_extract(net, data, device, seed, split, mode, *args):
    n = 30000 if split == "R" else 5000
    y = (np.arange(n) >= net.counts["train" if split == "R" else "val"]).astype(np.int64)
    common = dict(label=y, logits=np.zeros((n, 10), dtype=np.float32))
    if mode == "center":
        return dict(**common, m0=np.broadcast_to(0., (n, 146)))
    common["means"] = np.broadcast_to(0., (n, 5, 146))
    if mode == "old":
        return dict(**common, pooled=np.broadcast_to(np.float32(0), (n, 1, 146)))
    # 这里注入已沿图聚合的 1 行统计量，同拍归约另有独立数值测试。
    count = data[split]["edges"]*146
    return dict(**common, checked_error=1.e-13, checks=3, edge=np.zeros((1, 4, 11, 146)),
                counts=np.array([[[count, 100, 25, 20, 17]]*4]))


def simulate_probes(base, monkeypatch, *, same=True):
    fit, out = base/"fit", base/"probes"
    (base/"data").mkdir(mode=0o700)
    (base/"data/W.pt").touch(mode=0)
    train = simulate(fit, True, same)
    confirmed, reg = trained.registration(fit, train, "confirm")
    group = probe.tasks(confirmed)
    approval = read(audit.APPROVAL)
    approval.update(commit=train, split_sha256=lf(fit/"data.json"), screen_sha256=lf(fit/"screen.json"))
    approval["profile"]["files"] = {f: lf(fit/f) for f in approval["profile"]["files"]}
    save(base/"approval.json", approval)
    monkeypatch.setattr(audit, "APPROVAL", base/"approval.json")
    for m in (probe, audit):
        monkeypatch.setattr(m, "TRAIN", train)
    ready = ready_record()
    save(out/"ready.json", ready)
    plan = dict(commit=PROBE, train=train, lock=LOCK, approval=lf(audit.APPROVAL), plans=PLANS,
                historic=probe.HISTORIC, frozen=content_hash(read(fit/"frozen.json")), start_ns=20000,
                jobs=[j.key for j in group], library=ready["compiled"], code=ready["code"],
                trial=content_hash(ready))
    save(out/"registration.json", plan)
    assert group == audit.validate_plan(fit, plan, PROBE)
    with monkeypatch.context() as patch:
        patch.setattr(probe, "info", lambda root, job, reg: (OLD_REG.parent, read(OLD_REG), None)
                      if probe.family(job) == "old" else (fit, reg, None))
        patch.setattr(probe, "restore", fake_restore)
        patch.setattr(probe, "extract", fake_extract)
        patch.setattr(probe, "refit", fake_refit)
        patch.setattr(probe, "ridge_models", synthetic_ridge)
        data = read(fit/"data.json")["splits"]
        for job in group:
            probe.prepare_job(fit, out, job, reg, (job.seed-1) % 2, torch.device("cpu"),
                              (data, data), None, lambda: None, PROBE)
    frozen = audit.freeze(fit, out, PROBE, models=True)
    save(out/"frozen.json", dict(frozen, frozen_ns=time.time_ns()))
    return fit, out, group, train


def test_full_probe_receipts(tmp_path, monkeypatch):
    fit, out, group, _ = simulate_probes(tmp_path, monkeypatch, same=False)
    assert len(group) == 72 == audit.verified(fit, out, PROBE, models=True)["count"]
    for mode in ("old", "sync", "center"):
        job = next(j for j in group if probe.family(j) == mode)
        name = job.key+".json"
        start = read(out/"opened"/name)
        record = read(out/"reports"/name)
        if mode == "old":
            record["refit"]["continuous"]["shuffle"] = "f"*64
        elif mode == "sync":
            record["ridge"]["T"]["selected"] = .01
        else:
            record["fixed_v"]["changed"] = 5001
        with pytest.raises(ValueError):
            audit.validate_report(fit, read(out/"registration.json"), job, start, record)
    assert (tmp_path/"data/W.pt").stat().st_mode & 0o777 == 0
    with pytest.raises(FileExistsError):
        probe.save_arrays(out/"parameters"/(job.key+".npz"), {})


def test_synthetic_gate():
    ready = ready_record()
    for key in ("heads", "rows", "ridge"):
        tests = deepcopy(ready["tests"])
        lane = tests[1]["lanes"][-1]
        if key == "ridge":
            lane[key]["shape"][1] -= 1
        else:
            lane[key].pop()
        with pytest.raises(ValueError):
            validate_tests(tests, PROBE, ready["available"])
    with pytest.raises(ValueError):
        validate_tests(ready["tests"], PROBE, ready["peak_sum"])
