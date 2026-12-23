"""03f 用临时文件测试来源、锁表、数据边界、故障即停与受限重放。"""
import json
import subprocess
from copy import deepcopy
from itertools import count
from types import SimpleNamespace

import pytest
import torch

from conftest import ROOT
from gnn2snn.convert.output_search import ARMS, SITES, ZERO
from gnn2snn.output_gate import CASES


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    monkeypatch.chdir(ROOT)


def test_real_sources_without_data():
    from output_records import PLAN, metadata, previous, sources
    assert len(sources()) == 8
    for cell, seed in CASES:
        r = previous(cell, seed)
        row = dict(r, spec=PLAN, commit="e"*40)
        metadata(row, row["commit"], "100", cell, seed)
        for key, other in (("input_sha256", ["a"*64]*2), ("indices_sha256", "9"*64),
                           ("validation", True), ("commit", "d"*40), ("weights_sha256", "c"*64),
                           ("calibration_sha256", []), ("phase", "101"), ("batch_size", 128)):
            with pytest.raises(ValueError):
                metadata(dict(row, **{key: other}), row["commit"], "100", cell, seed)
        with pytest.raises(ValueError):
            metadata(row, row["commit"], "101", cell, seed)


def test_no_change_or_second_write(tmp_path):
    from output_records import freeze, restore
    theta = {k: torch.tensor([.001, 3.]) for k in SITES}
    plans = {a: dict(choice=ZERO, offset=torch.zeros(10)) for a in ARMS}
    plans["S"]["choice"] = ((5, 0), (6, 4))+ZERO[2:]
    lock = freeze(tmp_path/"tables.pt", plans, theta)
    assert lock["arms"]["S"]["scale_edge"] == 2 and lock["arms"]["S"]["timing_edge"] == 1
    actual = restore(tmp_path/"tables.pt", lock, theta)
    assert actual["S"]["choice"] == plans["S"]["choice"]
    with pytest.raises(FileExistsError):
        freeze(tmp_path/"tables.pt", plans, theta)
    with pytest.raises(ValueError):
        restore(tmp_path/"tables.pt", lock, {k: x*2 for k, x in theta.items()})
    for key, value in (("offset_sha256", "0"*64), ("choice", list(ZERO))):
        changed = deepcopy(lock)
        changed["arms"]["S"][key] = value
        with pytest.raises(ValueError):
            restore(tmp_path/"tables.pt", changed, theta)
    (tmp_path/"tables.pt").write_bytes(b"test")
    with pytest.raises(ValueError):
        restore(tmp_path/"tables.pt", lock, theta)
    plans["S"]["offset"][5] = float("nan")
    with pytest.raises(ValueError):
        freeze(tmp_path/"other.pt", plans, theta)


def test_queue_limits_and_interruption(monkeypatch, tmp_path):
    import output_queue as q
    root = tmp_path/"test"
    args = SimpleNamespace(phase=q.CPU, out=root, commit="f"*40, publication=None)
    with pytest.raises(FileNotFoundError):
        q.allowance(root, "100", args.commit)
    monkeypatch.setattr(q, "time", SimpleNamespace(monotonic=count(step=.1).__next__,
                                                  time_ns=count(step=300000000).__next__))
    def timeout(command, timeout, check):
        assert 21587 < timeout <= 21588 and not check
        raise subprocess.TimeoutExpired(command, timeout)

    monkeypatch.setattr(q.subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        q.supervise(args, ["fixture"])
    with pytest.raises(FileExistsError):
        q.supervise(args, ["fixture"])
    r = json.loads((root/"queue-check-gin.json").read_bytes())
    assert r["status"] == "indeterminate" and r["returncode"] is None
    with pytest.raises(ValueError):
        q.allowance(root, "100", args.commit)

    monkeypatch.setattr(q, "files", lambda *a: {})
    r.update(status="complete", returncode=0, seconds=1, end_ns=r["start_ns"]+10**9, files={})
    path = root/"queue-check-gin.json"
    path.write_text(json.dumps(r))
    assert q.allowance(root, "100", args.commit) == 3600
    with pytest.raises(ValueError):
        q.allowance(root, "100", "0"*40)
    for elapsed in (120, 3586, 3601):
        start = r["end_ns"]+1
        other = dict(r, phase="100", start_ns=start, seconds=elapsed,
                     end_ns=start+elapsed*10**9, allowance=3600)
        (root/"queue-100.json").write_text(json.dumps(other))
        if elapsed == 120:
            assert q.allowance(root, "101", args.commit) == 3480
        else:
            with pytest.raises(TimeoutError if elapsed < 3600 else ValueError):
                q.allowance(root, "101", args.commit)
    path.write_text(json.dumps(dict(r, seconds=21601, end_ns=r["start_ns"]+21601*10**9)))
    with pytest.raises(ValueError):
        q.allowance(root, "100", args.commit)


def test_no_label_or_gpu_search_if_cpu_missing(tmp_path, monkeypatch):
    import output_calibration as engine
    import output_seal as seal

    def forbidden(*args, **kwargs):
        raise AssertionError("未通过时不应进入搜索或读标签")

    args = SimpleNamespace(out=tmp_path, phase="100", publication=None)
    monkeypatch.setattr(engine, "prepare_inputs", forbidden)
    monkeypatch.setattr(seal, "calibrate", forbidden)
    with pytest.raises(FileNotFoundError):
        engine.execute(args, "a"*40)
    args.phase = "101"
    with pytest.raises(ValueError):
        seal.select(args, "a"*40, [], {})
    with pytest.raises(ValueError):
        engine.classify(args, "a"*40, [], {}, [], None)
    with pytest.raises(ValueError):
        seal.verify_private(args, "a"*40, [])


def test_publication_not_a_copied_file(tmp_path, monkeypatch):
    import audit_output as audit

    gate = {"trigger": False}
    monkeypatch.setattr(audit, "public", lambda *a: ([12], gate))
    commit, tagged = "c"*40, "b"*40
    with pytest.raises(ValueError, match="未全过"):
        audit.release(tmp_path, commit, tagged)
    gate["trigger"] = True
    with pytest.raises(ValueError):
        audit.release(tmp_path, commit, None)
    name = tmp_path/"published-100.json"
    name.write_text('{"files":{"record.json":"hash"}}')
    (tmp_path/"record.json").write_bytes(b"result")
    responses = {"published-100.json": name.read_bytes(), "record.json": b"result"}
    def git(cmd, **kw):
        return tagged if cmd[1] == "rev-parse" else responses[cmd[-1].split("/")[-1]]
    monkeypatch.setattr(audit.subprocess, "check_output", git)
    monkeypatch.setattr(audit.subprocess, "run", lambda cmd, **kw: None)
    assert audit.release(tmp_path, commit, tagged) == [12]
    with pytest.raises(ValueError):
        audit.release(tmp_path, commit, "d"*40)
    (tmp_path/"record.json").write_bytes(b"changed")
    with pytest.raises(ValueError):
        audit.release(tmp_path, commit, tagged)


def test_confirmation_cannot_select_or_reestimate(tmp_path, monkeypatch):
    import audit_output as audit
    import output_calibration as eng

    seen = []
    expected = ["prior"]*8
    monkeypatch.setattr(eng, "prerequisites", lambda *a: ["first", "second"])
    monkeypatch.setattr(eng, "read", lambda *a: {})
    monkeypatch.setattr(audit, "durations", lambda *a: None)
    monkeypatch.setattr(audit, "release", lambda *a: seen.append("release") or expected)
    monkeypatch.setattr(eng, "preflight", lambda *a: seen.append("verify M") or {"inputs": {}})
    monkeypatch.setattr(eng, "verify_private", lambda *a: seen.append("reuse") or [1]*8)
    monkeypatch.setattr(eng, "select", lambda *a: pytest.fail("确认批不能选档"))
    def classify(*args):
        assert args[-1] == expected
        seen.append("classify")
    monkeypatch.setattr(eng, "classify", classify)
    fake = SimpleNamespace(device_count=lambda: 1, get_device_name=lambda: "NVIDIA RTX 6000D",
                           reset_peak_memory_stats=lambda: None, max_memory_allocated=lambda: 1,
                           max_memory_reserved=lambda: 1)
    monkeypatch.setattr(eng, "torch", SimpleNamespace(cuda=fake))
    eng.execute(SimpleNamespace(out=tmp_path, phase="101", publication="f"*40), "a"*40)
    assert seen == ["release", "verify M", "reuse", "classify"]
