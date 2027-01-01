"""04o 故障与封存边界，均为合成调用。"""
import sys
from unittest.mock import Mock

from conftest import ROOT
import pytest
import torch

sys.path.insert(0, str(ROOT/"scripts"))

import readout_audit as audit
import readout_train as train
import run_readout_train as run
from direct_guard import write_record
from gin_study import content_hash
from if_scale_guard import paused
from readout_model import screen, waves


def test_pause_reload(tmp_path, monkeypatch):
    root = tmp_path/"fit"
    root.mkdir()
    (tmp_path/"data").mkdir(mode=0o700)
    (tmp_path/"data/W.pt").touch(mode=0)
    monkeypatch.setattr(run, "check_device", lambda c: None)
    monkeypatch.setattr(run, "configure", lambda *a: torch.device("cpu"))
    monkeypatch.setattr(run, "development", lambda *a: None)
    monkeypatch.setattr(train, "can_run", lambda r, c, *a: not paused(r, c))
    monkeypatch.setattr(train, "learn", lambda *a: True)
    monkeypatch.setattr(train, "read_row", lambda *a: {"history": []})
    gate = Mock()
    seen = []

    def replay(r, job, *a, **kw):
        assert r == root
        (root/"pause0").touch()
        seen.append(job.key)

    monkeypatch.setattr(train, "replay", replay)
    run.lane_train(0, 0, root, screen(), dict(commit="a"*40), gate)
    assert seen == [screen()[0].key]
    assert gate.wait.call_count == 2+len(waves(screen(), 0))
    gate.abort.assert_not_called()


def test_stop_before_selection(tmp_path, monkeypatch):
    root = tmp_path/"fit"
    root.mkdir()
    b = dict(feasible=True)
    write_record(root/"budget.json", b)
    monkeypatch.setattr(run, "clear", lambda: None)
    monkeypatch.setattr(run, "sealed", lambda *a: None)
    monkeypatch.setattr(run.audit, "budget", lambda *a: b)
    monkeypatch.setattr(run, "prepare", lambda *a: {})
    monkeypatch.setattr(run.audit, "make_registration", lambda *a: ([], {}))
    monkeypatch.setattr(run, "pair", lambda *a: (root/"pause1").touch())
    assert run.coordinate(root, "a"*40, "train") == 75
    assert (root/"screen.json").exists() and not (root/"selected.json").exists()
    assert not (root/"confirm.json").exists() and not (root/"frozen.json").exists()
    with pytest.raises(ValueError):
        run.coordinate(root, "a"*40, "train")


def test_selection_uses_val_and_binds_files(tmp_path, monkeypatch):
    root = tmp_path
    jobs = screen()
    rows = {}
    for f in audit.TOP:
        write_record(root/f, {})
    for card in (0, 1):
        for wave, group in enumerate(waves(jobs, card)):
            for j in group:
                val = 1000+j.percent+j.l2
                r = dict(weights_sha256=f"{jobs.index(j):064x}", card=card, val_score=val/50,
                         windows=[[card, 2+2*wave, 3+2*wave]], selected_epoch=1)
                rows[j.key] = r
                write_record(root/"training"/(j.key+".json"), r)
                write_record(root/"reload"/(j.key+".json"), dict(key=j.key,
                             training=content_hash(r), weights=r["weights_sha256"], epoch=1,
                             val=val, train=30000-val, card=card))
    monkeypatch.setattr(audit, "registration", lambda *a: (jobs, dict(
        start_ns=1, commit="x", extra=True)))
    monkeypatch.setattr(audit, "valid_trajectory", lambda r, j, *a: rows[j.key])
    obj = audit.freeze_screen(root, "x", reconstruct=True)
    assert obj["chosen"]["RO"] == [20, 3] and obj["chosen"]["IL"] == [20, 1]
    assert len(obj["aliases"]["RO*"]) == 16 and len(obj["aliases"]["RO0"]) == 8
    write_record(root/"selected.json", dict(obj, frozen_ns=100))
    audit.verified_screen(root, "x")
    (root/"training"/(jobs[0].key+".json")).write_text("{}\n", encoding="utf8")
    with pytest.raises(ValueError):
        audit.verified_screen(root, "x")
