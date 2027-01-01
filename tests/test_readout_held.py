"""04o 合成数据模拟联合冻结和单次前向，不打开服务器数据。"""
from collections import namedtuple
import sys
import time
import json

import numpy as np
import pytest
from conftest import ROOT
from test_readout_probe_receipts import fake_restore, simulate_probes
from test_readout_receipts import save

sys.path.insert(0, str(ROOT/"scripts"))

from direct_export import read
from gin_study import content_hash
import readout_audit as model
import readout_held as held
import readout_seal as seal
import run_readout_held as runner
import readout_held_trial as rehearsal
from readout_model import screen
from readout_probe import historic
from run_readout_held import coordinate, once

EVAL = "c"*40


def held_cache(net, data, device, seed, split, mode, lib, workers):
    assert split == "W" and len(data) == 5000 and mode in ("sync", "plain", "center")
    y = np.arange(5000) % 10
    logits = np.eye(10, dtype=np.float32)[(y+(np.arange(5000) >= 3000)) % 10]
    cache = dict(label=y, logits=logits)
    if mode == "center":
        cache["m0"] = np.zeros((5000, 146))
    if mode == "sync":
        cache.update(means=np.zeros((5000, 5, 146)), counts=np.zeros((5000, 4, 5), np.int64),
                     edge=np.zeros((5000, 4, 11, 146)))
        cache["counts"][0] = np.array([[8000*146, 240000, 50000, 40000, 26000]]*4)
    return cache


def fake_evaluation(root, monkeypatch, *, same=True):
    fit, probe, _, train = simulate_probes(root, monkeypatch, same=same)
    folder = root/"evaluation"
    folder.mkdir(mode=0o700)
    monkeypatch.setattr(seal, "TRAIN", train)
    monkeypatch.setattr(held, "TRAIN", train)
    jobs, reg = model.registration(fit, train, "confirm")
    trial = [dict(card=card, commit=EVAL, synthetic=True, peak_bytes=1024,
                  cases=[dict(key=j.key, mode=held.pulse_mode(j), rows=5000, hash="a"*64,
                              start_ns=time.time_ns(), done_ns=time.time_ns())
                         for j in rehearsal.scenarios(card)]) for card in (0, 1)]
    locked = seal.joint(fit, probe, EVAL, time.time_ns(), trial, parameters=True)
    save(folder/"joint.json", locked)
    assert locked == seal.verify_joint(fit, probe, folder, EVAL)
    mark = dict(commit=EVAL, joint=content_hash(locked), start_ns=time.time_ns())
    save(fit/"release.json", mark)
    with pytest.raises(ValueError, match="W 已开启"):
        once(fit, probe, folder, EVAL)
    # 每种读出实际经过一次合成特征写盘和评分，其余复用已模拟的字段以节约磁盘。
    first = {}
    with monkeypatch.context() as patch:
        patch.setattr(held, "extract", held_cache)
        patch.setattr(held, "restore", fake_restore)
        for job in jobs:
            mode = held.pulse_mode(job)
            name = job.key+".json"
            save(folder/"pressure"/name, dict(key=job.key, card=(job.seed-1) % 2, reason=None,
                 checks=[dict(ns=time.time_ns(), free=50000, ratio=None, sm=0., loads=0)]))
            if mode not in first:
                args = (fit, folder, job, reg, mark, range(5000), None, None)
                held.capture(*args)
                with pytest.raises(ValueError, match="不得重复评估"):
                    held.capture(*args)
                first[mode] = read(folder/"captured"/name)
            else:
                at = held.start_record(read(fit/"training"/name), job, mark, time.time_ns())
                save(folder/"opened"/name, at)
                save(folder/"captured"/name, dict(**at, rows=5000, labels=first[mode]["labels"],
                                                   raw=first[mode]["raw"], done_ns=time.time_ns()))
    capture = seal.capture_manifest(fit, probe, folder, EVAL)
    save(folder/"capture.json", capture)
    examples = {}
    for job in jobs:
        mode = held.pulse_mode(job)
        name = job.key+".json"
        if mode not in examples:
            held.score(folder, probe, job, capture)
            with pytest.raises(ValueError, match="已开始过计分"):
                held.score(folder, probe, job, capture)
            examples[mode] = read(folder/"scores"/name)["result"]
        else:
            item = dict(key=job.key, captured=content_hash(read(folder/"captured"/name)),
                        seal=content_hash(capture), ns=time.time_ns())
            save(folder/"scoring"/name, item)
            save(folder/"scores"/name, dict(**item, result=examples[mode], done_ns=time.time_ns()))
    save(folder/"seal.json", seal.finish(fit, probe, folder, EVAL))
    return fit, probe, folder, jobs


def test_held_chain(tmp_path, monkeypatch):
    fit, probe, folder, jobs = fake_evaluation(tmp_path, monkeypatch)
    assert seal.verified(fit, probe, folder, EVAL)["count"] == 96
    with pytest.raises(ValueError, match="禁止重复计分"):
        coordinate(fit, probe, folder, EVAL, "score")
    assert (tmp_path/"data/W.pt").stat().st_mode & 0o777 == 0
    path = folder/"scores"/(jobs[0].key+".json")
    record = read(path)
    assert record["result"]["network"]["correct"] == 3000
    assert record["result"]["ridge"]["T"]["correct"] == 500
    record["result"]["ridge"]["T"]["correct"] += 1
    path.write_text(json.dumps(record), encoding="utf8")
    with pytest.raises(ValueError, match="位图"):
        seal.verified(fit, probe, folder, EVAL)
    path = folder/"captured"/(jobs[-1].key+".json")
    path.write_text(json.dumps(dict(read(path), labels="e"*64)), encoding="utf8")
    with pytest.raises(ValueError, match="图序"):
        seal.verify_capture(fit, probe, folder, EVAL)


def test_release_exclusions():
    for job in [screen()[0], historic()[0]]:
        with pytest.raises(ValueError, match="禁止"):
            held.pulse_mode(job)
    with pytest.raises(ValueError):
        held.pack_correct(np.ones(4999, bool))
    with pytest.raises(ValueError):
        held.verify_bitmap(dict(bitmap="00"*625, correct=1))
    with pytest.raises(ValueError):
        held.verify_bitmap(dict(bitmap="00"*626, correct=0))


@pytest.mark.parametrize("broken", [None, 0, 1])
def test_launch_permissions(tmp_path, monkeypatch, broken):
    fit, probe, out = (tmp_path/d for d in ("fit", "probes", "evaluation"))
    for p in (fit, probe, out, tmp_path/"data"):
        p.mkdir(mode=0o700)
    path = tmp_path/"data/W.pt"
    path.touch(mode=0)
    locked = dict(joint_ns=time.time_ns(), commit=EVAL)
    save(out/"joint.json", locked)
    jobs = [j for card in (0, 1) for j in rehearsal.scenarios(card)]
    reg = dict(commit=runner.TRAIN, jobs=[j.key for j in jobs], data={"splits": {"W": {"file": "x"}}})
    monkeypatch.setattr(runner, "verify_joint", lambda *a, **kw: locked)
    monkeypatch.setattr(runner, "check_models", lambda *a: None)
    monkeypatch.setattr(runner, "check_device", lambda *a: None)
    monkeypatch.setattr(runner, "clear", lambda: None)
    monkeypatch.setattr(runner, "source", lambda: EVAL)
    monkeypatch.setattr(runner, "sha256", lambda p: "x")
    monkeypatch.setattr(runner.models, "registration", lambda *a: (jobs, reg))
    monkeypatch.setattr(runner, "library", lambda p: None)
    monkeypatch.setattr(runner, "pressure", lambda *a: (None, []))
    monkeypatch.setattr(runner.shutil, "disk_usage", lambda p: namedtuple("Disk", "free")(24*2**30))
    monkeypatch.setattr(runner, "capture_manifest", lambda *a: {"count": len(jobs)})
    events = []

    def device(card, lane):
        events.append(("device", card))
        return card

    def load(p, meta):
        assert p == path and path.stat().st_mode & 0o777 == 0o400
        assert events[-1][0] == "device" and (fit/"release.json").exists()
        events.append(("data", events[-1][1]))
        return None

    def capture(fit, folder, job, reg, mark, w, device, lib):
        assert events[-1] == ("data", device)
        (folder/"raw").mkdir(exist_ok=True)
        (folder/"raw"/(job.key+".npz")).touch(exist_ok=False)

    class FakeProcess:
        def __init__(self, command):
            self.card = int(command[-1])
            assert path.stat().st_mode & 0o777 == 0o400 and command[-3] == "capture"
            if broken != self.card:
                runner.worker(fit, probe, out, EVAL, self.card)

        def wait(self):
            return int(broken == self.card)

    monkeypatch.setattr(runner, "configure", device)
    monkeypatch.setattr(runner, "checked", load)
    monkeypatch.setattr(runner, "capture", capture)
    monkeypatch.setattr(runner.subprocess, "Popen", FakeProcess)
    if broken is None:
        runner.once(fit, probe, out, EVAL)
        assert read(out/"capture.json")["count"] == 6
        assert events == [("device", 0), ("data", 0), ("device", 1), ("data", 1)]
    else:
        with pytest.raises(ValueError, match="前向中断"):
            runner.once(fit, probe, out, EVAL)
        assert not (out/"capture.json").exists()
    assert path.stat().st_mode & 0o777 == 0 and (fit/"release.json").is_file()
    with pytest.raises(ValueError, match="W 已开启"):
        runner.once(fit, probe, out, EVAL)
