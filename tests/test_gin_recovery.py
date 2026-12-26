"""只用合成输入验证断点、原始时间窗、原轨迹与复位。"""
import copy
import sys
import time

import pytest
import torch
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))
import direct_guard as guard
import gin_dose_train as original
import gin_recovery as proof
import gin_recovery_train as train
from batch_packed import synthetic
from direct_export import read
from gin_inputs import packed
from gin_learn import folders
from gnn2snn.teachers.state import atomic_save, sha256, versions

CPU = torch.device("cpu")


class Interrupt(Exception):
    pass


def setup(root, monkeypatch, cut, limit=5, job=proof.JOBS[1]):
    reg = dict(commit=proof.ORIGINAL, start_ns=time.time_ns(), data=dict(seed=41027), versions=versions())
    datasets = (packed(synthetic(17, 532)), packed(synthetic(11, 952)))
    stop = lambda cfg, epoch, lr, sec: epoch >= limit
    monkeypatch.setattr(original, "should_stop", stop)
    monkeypatch.setattr(train, "should_stop", stop)

    def stop_after(state, path):
        atomic_save(state, path)
        if path.name == "last.pt" and len(state["history"]) == cut:
            raise Interrupt

    with monkeypatch.context() as patch:
        patch.setattr(original, "atomic_save", stop_after)
        with pytest.raises(Interrupt):
            original.learn(job, root, reg, CPU, 0, datasets)
    folder, output = folders(root, job)
    assert not output.exists() and {x.name for x in folder.iterdir()} == {"last.pt"}
    ckpt = folder/"last.pt"
    state = torch.load(ckpt, weights_only=True, map_location="cpu")
    for i in range(11):
        guard.write_record(root/"training"/f"peer{i}-s{job.seed}.json", dict(
            key=f"gcn-peer{i}", shuffle=state["shuffle"], init=state["meta"]["init"]))
    stamp = proof.incident("8"*40, time.time_ns())
    stamp["anchor"]["failed_ns"] = str(time.time_ns())
    stamp["anchor"]["last"][job.key] = sha256(ckpt)
    stamp["start_ns"] = time.time_ns()
    return job, reg, datasets, stamp, ckpt, output, state


@pytest.mark.parametrize("cut", (1, 2, 4, 5))
def test_exact_resume(tmp_path, monkeypatch, cut):
    root, ref = tmp_path/"interrupted", tmp_path/"continuous"
    job, reg, datasets, stamp, ckpt, path, start = setup(root, monkeypatch, cut)
    original.learn(job, ref, reg, CPU, 0, datasets)
    uninterrupted = torch.load(folders(ref, job)[0]/"last.pt", weights_only=True)
    args = job, root, reg, CPU
    bundle = train.prepare(*args, datasets, stamp["anchor"])
    torch.rand(19)
    if cut == 5:
        monkeypatch.setattr(train, "epoch_pass", lambda *a: pytest.fail("不得重复终态训练"))
    train.resume(*args, bundle, stamp)
    resumed = torch.load(ckpt, weights_only=True)
    row = read(path)
    proof.check_row(row, stamp)
    assert row["windows"][:1] == start["windows"] and len(row["windows"]) == 1+(cut < 5)
    assert row["history"][:cut] == start["history"] and row["shuffle"][:cut] == start["shuffle"]
    assert row["recovery"] == proof.receipt(start, stamp, job)
    if cut == 5:
        assert train.equal(start, resumed) and sha256(ckpt) == stamp["anchor"]["last"][job.key]
    for key in ("model", "optimizer", "scheduler", "shuffle", "rng", "selected_epoch", "best", "done"):
        assert train.equal(resumed[key], uninterrupted[key]), key
    for a, b in zip(resumed["history"], uninterrupted["history"], strict=True):
        assert all(a[key] == b[key] for key in a if not key.endswith("_seconds"))
    with pytest.raises(ValueError):
        train.prepare(*args, datasets, stamp["anchor"])
    with pytest.raises(ValueError):
        train.resume(*args, bundle, stamp)
    with pytest.raises(ValueError):
        proof.check_row(dict(row, windows=row["windows"][:1] if cut < 5 else row["windows"]*2), stamp)
    with pytest.raises(ValueError):
        proof.check_row(dict(row, key="other"), stamp)
    row["history"][0]["train_loss"] += .01
    with pytest.raises(ValueError):
        proof.check_row(row, stamp)


def test_corruption_and_stop(tmp_path, monkeypatch):
    j, reg, datasets, stamp, ckpt, path, s = setup(tmp_path, monkeypatch, 2)
    for what in ("hash", "meta", "shuffle", "rng", "best", "step", "scheduler", "done", "window",
                 "selected", "model", "time", "peak_moment", "learning_rate", "stale"):
        state = copy.deepcopy(s)
        if what == "meta":
            state["meta"]["commit"] = "9"*40
        elif what == "shuffle":
            state["shuffle"][0] = "1"*64
        elif what == "rng":
            state["rng"]["shuffle"][0] ^= 1
        elif what == "step":
            state["optimizer"]["state"][0]["step"] += 1
        elif what == "scheduler":
            state["scheduler"]["num_bad_epochs"] += 1
        elif what == "done":
            state["done"] = True
        elif what == "window":
            state["windows"][0][0] = 1
        elif what == "selected":
            state["selected_epoch"] = 3-state["selected_epoch"]
        elif what == "time":
            state["elapsed"] = -1
        elif what == "peak_moment":
            state["optimizer"]["state"][0]["exp_avg_sq"].fill_(-1.)
        elif what == "learning_rate":
            state["optimizer"]["param_groups"][0]["lr"] /= 2
        elif what == "stale":
            (tmp_path/"training"/"peer0-s915.json").write_text(
                '{"shuffle":["bad"],"key":"gcn-0","init":"bad"}', encoding="utf-8")
        elif what in ("best", "model"):
            next(iter(state[what].values())).fill_(float("nan"))
        atomic_save(state, ckpt)
        stamp["anchor"]["last"][j.key] = sha256(ckpt) if what != "hash" else "0"*64
        with pytest.raises(ValueError):
            train.prepare(j, tmp_path, reg, CPU, datasets, stamp["anchor"])
        assert not path.exists() and not (tmp_path/"incident.json").exists()


def test_check_boundary_and_scheduler(tmp_path, monkeypatch):
    # 强制第一次降学习率，覆盖步前和步后不同、911 只可在整 20 轮中断。
    step = original.epoch_pass

    def fixed_val(*args):
        metrics = step(*args)
        if len(args) == 4:
            metrics["loss"] = 2.
        return metrics

    monkeypatch.setattr(original, "epoch_pass", fixed_val)
    for cut in (19, 20):
        root = tmp_path/str(cut)
        job, reg, ds, stamp, _, _, state = setup(root, monkeypatch, cut, 21, proof.JOBS[0])
        assert state["history"][11]["lr"] == 2*state["history"][12]["lr"]
        if cut == 19:
            with pytest.raises(ValueError, match="前缀"):
                train.prepare(job, root, reg, CPU, ds, stamp["anchor"])
        else:
            train.prepare(job, root, reg, CPU, ds, stamp["anchor"])


def test_witness_and_originals(tmp_path):
    stamp = proof.incident("f"*40, time.time_ns())
    guard.write_record(tmp_path/"incident.json", stamp)
    assert proof.binding(tmp_path, "f"*40)["recovery_commit"] == "f"*40
    with pytest.raises(ValueError):
        proof.binding(tmp_path, "e"*40)
    with pytest.raises(ValueError):
        proof.originals({"registration.json": "bad"})
    (tmp_path/"failed").touch()
    with pytest.raises(ValueError):
        proof.binding(tmp_path)
    with pytest.raises(ValueError):
        proof.check_row(dict(key="unknown", windows=[[0, 1, 2], [0, 3, 4]]), stamp)
    with pytest.raises(ValueError):
        proof.incident(proof.ORIGINAL, time.time_ns())
