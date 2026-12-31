"""04n 第二部分。原服务器上只用合成数据核对，包括暂停和不可重复评分。"""
import sys
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from conftest import ROOT
from torch import nn

sys.path.insert(0, str(ROOT/"scripts"))

import gin_dose_train as shared
import if_scale_audit as audit
import if_scale_guard as guard
import if_scale_train as train
import run_if_scale_train as run
from batch_packed import synthetic
from direct_export import read
from gin_inputs import packed
from gin_learn import folders, parameters
from gin_mech_probe import unpack_bits
from gin_study import content_hash
from gnn2snn.direct_train.network import Steps
from gnn2snn.teachers.state import seed_all
from if_scale_budget import EPOCHS, MEMORY, estimate
from if_scale_data import SPLIT, head_keys
from if_scale_model import (SEEDS, TAGS, Run, build, initial, jobs, optimizer, waves)


def fake_profile(time=6.):
    profiles = []
    for card in (0, 1):
        measured = [dict(keys=[j.key for j in group], side=group[0].kind, card=card,
                         lanes=4, train_seconds=time, val_seconds=.6, peak=2**30)
                    for group in waves(card, True)]
        profiles.append(dict(measured=measured))
    return profiles


def test_matrix_and_lock():
    assert audit.source_data()["data"]["seed"] == SPLIT
    assert len(jobs(True)) == 120 and len(jobs(False)) == 112
    for card in (0, 1):
        groups = waves(card, True)
        assert all([j.seed for j in g] == list(SEEDS[card::2]) for g in groups)
        assert tuple(g[0].tag for g in groups) == TAGS
    for tag in ("gin-P", "gcn-S", "gin-G"):
        with pytest.raises(ValueError):
            Run(tag, 1011)
    with pytest.raises(ValueError):
        Run("gcn-A", 1001)
    with pytest.raises(ValueError):
        jobs("yes")
    hashes = initial(True)
    for j in jobs(True):
        assert (hashes[j.key] == hashes[Run(j.family+"-A", j.seed).key]) == (j.arm not in ("I", "R"))


def test_budget():
    p = fake_profile()
    b = estimate(p)
    assert b["feasible"] and b["with_g"] and EPOCHS == 240
    assert b["seconds"]["gcn-A"] == pytest.approx(274*6/96+40*.6/32)
    p[1]["measured"][-1]["peak"] = MEMORY
    assert not estimate(p)["with_g"] and estimate(p)["feasible"]
    p[0]["measured"][0]["peak"] = MEMORY
    assert not estimate(p)["feasible"]
    p = fake_profile()
    p[0]["measured"][-1]["train_seconds"] = 200.
    assert not estimate(p)["with_g"] and estimate(p)["feasible"]
    p[1]["measured"][3]["train_seconds"] = 200.
    assert not estimate(p)["feasible"]
    p[0]["measured"].pop()
    with pytest.raises(ValueError):
        estimate(p)


def fresh(tag):
    j = Run(tag, 1011)
    seed_all(j.seed)
    return j, build(j, j.config())


@pytest.mark.parametrize("tag", TAGS)
def test_forward_and_groups(tag):
    job, model = fresh(tag)
    cfg = job.config()
    assert (cfg.lr, cfg.batch_size, cfg.clip_norm, cfg.plus) == (.004, 128, None, False)
    opt, sch = optimizer(model, cfg, job)
    assert all(g["lr"] == .004 and g["eps"] == 1e-8 for g in opt.param_groups)
    assert isinstance(sch, torch.optim.lr_scheduler.ReduceLROnPlateau) and sch.factor == .5
    for name, p in model.named_parameters():
        wd, = [g["weight_decay"] for g in opt.param_groups if any(v is p for v in g["params"])]
        assert wd == (job.params.decay/job.d**2 if name in head_keys(job.family) else job.params.decay)
    base, original = fresh(job.family+("-A" if job.steps else "-C"))
    b = packed(synthetic(11, 10003))(list(range(11)))
    model.eval()
    original.eval()
    out = model(b)
    expected = original(b) * job.description()["init"]/job.d
    torch.testing.assert_close(out, expected, atol=2e-4, rtol=1e-4)
    if job.steps:
        assert len([m for m in model.modules() if isinstance(m, Steps)]) == (8 if job.family == "gin" else 6)
    if job.arm == "G":
        assert torch.equal(out, original(b))
        seen = {}
        for net in (original, model):
            rec = {}
            handles = [m.register_forward_hook(lambda mod, args, o, k=n: rec.update({k: o.detach()}))
                       for n, m in net.named_modules() if isinstance(m, Steps)]
            net.train()
            score = net(b)
            score.square().sum().backward()
            for h in handles:
                h.remove()
            seen[net] = rec
        assert len(seen[model]) == 6
        assert all(torch.equal(x, seen[original][n]) for n, x in seen[model].items())
        for name, layer in model.named_modules():
            if isinstance(layer, Steps):
                assert layer.node.surrogate_function.alpha == (.5 if name in ("head.1", "head.3") else 2.)
        assert not torch.equal(model.head[0].weight.grad, original.head[0].weight.grad)


@pytest.mark.parametrize("tag", ["gcn-P2", "gcn-P8"])
def test_adam_coupled(tag):
    job, raw = fresh(tag)
    _, eff = fresh("gcn-P")
    raw.double()
    eff.double()
    d = job.d
    with torch.no_grad():
        for p in eff.head[4].parameters():
            p.div_(d)
    a, sa = optimizer(raw, job.config(), job)
    b = torch.optim.Adam([dict(params=[p for n, p in eff.named_parameters()
                                       if n not in head_keys("gcn")]),
                          dict(params=eff.head[4].parameters(), lr=.004/d, eps=1e-8*d)],
                         lr=.004, weight_decay=1e-4)
    sb = torch.optim.lr_scheduler.ReduceLROnPlateau(b, factor=.5, patience=10)
    batch = packed(synthetic(13, 131))(list(range(13)))
    batch.x = batch.x.double()
    for i in range(13):
        for net, opt, sch in ((raw, a, sa), (eff, b, sb)):
            seed_all(600+i)
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(batch), batch.y)
            loss.backward()
            opt.step()
            sch.step(1.)
        for n, v in raw.named_parameters():
            u = eff.get_parameter(n)
            torch.testing.assert_close(v/(d if n in head_keys("gcn") else 1.), u,
                                       rtol=1e-7, atol=2e-9)
    assert a.param_groups[0]["lr"] == a.param_groups[1]["lr"] == .002
    assert b.param_groups[1]["lr"] == .002/d


def test_sm_and_device(monkeypatch):
    out = "# gpu pid type sm mem\n1 80 C - -\n1 81 C 13 5\n1 91 C 99 1\n"*3
    assert guard.sm_total(out, 1, {80, 81}) == 13
    with pytest.raises(ValueError):
        guard.sm_total(out, 0, {80, 81})
    with pytest.raises(ValueError):
        guard.sm_total(out, 1, {82})
    monkeypatch.setattr(guard, "smi", lambda *a: "GPU-123")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-123")
    guard.check_device(1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError):
        guard.check_device(1)


def test_pressure():
    ok = dict(sm=25., loads=8192, free=16384)
    busy = dict(ok, sm=26.)
    seen = []

    def check(*obs, seconds=1.5):
        seen.clear()
        history = [dict(train_seconds=seconds, val_seconds=0.)]*20
        return guard.pressure(1, history, 1., reader=Mock(side_effect=obs), wait=seen.append)[0]

    assert check(ok) is None and not seen
    assert check(busy, ok) is None and seen == [60]
    assert check(busy, busy) == "busy" and seen == [60]
    assert check(dict(ok, free=12287)) == "memory" and not seen
    assert check(ok, ok, seconds=1.501) == "busy"
    assert check(FileNotFoundError(), ok) is None and seen == [1]
    assert check(OSError(), ValueError(), OSError()) == "query" and seen == [1, 1]
    assert check(dict(ok, loads=0, sm=0), seconds=8.) is None
    for case in (dict(ok, loads=8193), dict(ok, free=16383)):
        assert check(case, case) == "busy"


def test_pause_saved(tmp_path):
    data = packed(synthetic(15, 7666))
    dev = torch.device("cpu")
    j, model = fresh("gcn-P8")
    reg = dict(commit="a"*40, initial={j.key: parameters(model)[1]}, data=dict(seed=SPLIT))
    (tmp_path/"pause0").touch()
    assert not train.learn(j, tmp_path, reg, dev, 0, (data, data))
    folder, out = folders(tmp_path, j)
    state = torch.load(folder/"last.pt", map_location="cpu", weights_only=True)
    assert not out.exists() and not state["done"] and len(state["history"]) == 1
    assert len(state["optimizer"]["param_groups"]) == 2
    assert state["rng"]["shuffle"].numel() > 0 and "scheduler" in state
    assert guard.any_pause(tmp_path) and not guard.paused(tmp_path, 1)


def test_pause_exit_and_release(tmp_path, monkeypatch):
    root = tmp_path/"fit"
    root.mkdir()
    path = tmp_path/"data/U.pt"
    path.parent.mkdir()
    path.touch(mode=0)
    assert run.sealed(root) == path
    monkeypatch.setattr(run, "clear", lambda: None)
    monkeypatch.setattr(audit, "make_registration", lambda *a: dict(with_g=False))
    monkeypatch.setattr(run, "initial", lambda g: {})
    monkeypatch.setattr(run, "pair", lambda *a: (root/"pause1").touch())
    assert run.coordinate(root, "a"*40, "train") == 75
    assert not (root/"frozen.json").exists() and run.sealed(root) == path
    with pytest.raises(ValueError):
        run.coordinate(root, "a"*40, "holdout")


def test_lane_finishes_reload_then_stops(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "check_device", lambda c: None)
    monkeypatch.setattr(run, "configure", lambda *a: torch.device("cpu"))
    monkeypatch.setattr(run, "development", lambda *a: None)
    monkeypatch.setattr(train, "can_run", lambda root, c, *a: not guard.paused(root, c))
    monkeypatch.setattr(train, "learn", lambda *a: True)
    monkeypatch.setattr(train, "read_row", lambda *a: {"history": []})
    path = tmp_path/"data/U.pt"
    path.parent.mkdir()
    path.touch(mode=0)
    root = tmp_path/"fit"
    root.mkdir()
    gate = Mock()
    completed = []
    def reload(folder, job, *a, **kw):
        assert folder == root
        (root/"pause0").touch()
        completed.append(job.key)
    monkeypatch.setattr(train, "replay", reload)
    run.lane_train(0, 0, root, dict(with_g=False, commit="x"), gate)
    assert completed == [Run("gcn-A", 1011).key]
    gate.wait.assert_called_once()


def test_one_shot(tmp_path, monkeypatch):
    j, model = fresh("gin-B")
    row = dict(weights_sha256="a"*64, selected_epoch=3)
    monkeypatch.setattr(shared, "restore", lambda *args, **kw: (row, model, model.state_dict()))
    bits = np.arange(5000) % 3 == 0
    predict = Mock(return_value=bits)
    monkeypatch.setattr(shared, "predict", predict)
    shared.holdout(tmp_path, j, {}, None, 0, None, "b"*64)
    with pytest.raises(FileExistsError):
        shared.holdout(tmp_path, j, {}, None, 0, None, "b"*64)
    assert predict.call_count == 1
    obj = read(tmp_path/"holdout"/(j.key+".json"))
    assert obj["training"] == content_hash(row) and np.array_equal(unpack_bits(obj["bitmap"]), bits)


def test_holdout_device_and_failure(tmp_path, monkeypatch):
    # 模拟已由协调器执行完空卡检查的子进程。评估中别的任务入卡不应废掉已评部分。
    check = Mock()
    monkeypatch.setattr(run, "check_device", check)
    monkeypatch.setattr(run.guard, "check_card", Mock(side_effect=AssertionError("不重查独占")))
    monkeypatch.setattr(run, "configure", lambda *a: None)
    monkeypatch.setattr(run, "checked", lambda *a: None)
    stamp = {"commit": "a"*40, "frozen_ns": 11}
    reg = {"with_g": False, "data": {"splits": {"U": {}}}}
    monkeypatch.setattr(audit, "registration", lambda *a: reg)
    monkeypatch.setattr(audit, "verified", lambda *a: stamp)
    release = dict(commit=stamp["commit"], frozen=content_hash(stamp), start_ns=12)
    roots = [tmp_path/"full", tmp_path/"interrupted"]

    def predict_once(root, job, *args, **kwargs):
        seen.append(job.key)
        if root == roots[1]:
            (root/"failed").touch()

    monkeypatch.setattr(run, "holdout", predict_once)
    expected = [j.key for j in jobs(False) if j.seed % 2 == 0]
    for root in roots:
        run.guard.write_record(root/"control"/"holdout.json", stamp)
        run.guard.write_record(root/"release.json", release)
        seen = []
        if root == roots[0]:
            run.at_card(root, stamp["commit"], "holdout", 1)
            assert seen == expected and check.call_count == 1+len(expected)
            assert all(c.args == (1,) for c in check.call_args_list)
        else:
            with pytest.raises(ValueError, match="停止评估"):
                run.at_card(root, stamp["commit"], "holdout", 1)
            assert seen == expected[:1]
    monkeypatch.setattr(run.guard, "gpu_pids", lambda card: {77} if card else set())
    with pytest.raises(ValueError, match="两张空卡"):
        run.clear()
