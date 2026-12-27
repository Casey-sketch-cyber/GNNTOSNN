"""在临时合成文件上验证开包路径、封存时序和训练审核。"""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from countgin import isolation as iso
from countgin.audit import inspect_curve
from countgin.base import record, save_pack
from countgin.schedule import GROUPS, assignment
from countgin.spec import NETS, PATIENCE


def test_closed_inputs(tmp_path, monkeypatch):
    root = tmp_path/"organize"
    (tmp_path/"private").mkdir()
    packets = {}
    for key in iso.DATA:
        (root/key).mkdir(parents=True)
        for role in "HY":
            for i in range(10):
                ref = f"{key}/{role}{i}.npz"
                save_pack(root/ref, {"signal": np.arange(3)}, True)
                packets[ref] = iso.metadata(root/ref)
    sha = record(tmp_path/"private/closed.json", {"seal": packets})
    monkeypatch.setattr(iso, "CLOSED", sha)
    paths = iso.transition(tmp_path, "H")
    assert len(paths) == 30
    iso.release(paths, True)
    with pytest.raises(ValueError):
        iso.release(paths, True)
    iso.seal_state(tmp_path, "Y")
    iso.release(paths, False)
    with pytest.raises(ValueError):
        iso.transition(tmp_path, "H")
    with pytest.raises(ValueError):
        iso.open_inputs(tmp_path, "rb", 0, "fit", {"rb/H0.npz": "not_allowed"})
    with pytest.raises(ValueError):
        iso.open_inputs(tmp_path, "rb", 0, "net", {"rb/Y0.npz": "not_allowed"})


def test_open_only_own_fold(tmp_path):
    root = tmp_path/"organize"/"rb"
    root.mkdir(parents=True)
    arr = {"signal": np.arange(10)}
    hashes = {"rb/"+k: save_pack(root/k, arr) for k in ("T1.npz", "V1.npz", "T2.npz")}
    allowed = {p: hashes[p] for p in iso.names("rb", 1, "fit")}
    opened = iso.log_opens(tmp_path, allowed)
    packs = iso.open_inputs(tmp_path, "rb", 1, "fit", allowed)
    assert set(packs) == {"T", "V"} and set(allowed) == opened
    with pytest.raises(ValueError):
        (root/"T2.npz").read_bytes()


def test_strict_ties_and_stop():
    t = {"method": "mean", "val": [[2, .1], [3, .4], [3, .39]]+[[3, .39]]*PATIENCE,
         "chosen": 3}
    inspect_curve(t, 5)
    with pytest.raises(ValueError):
        inspect_curve(dict(t, chosen=4), 5)
    with pytest.raises(ValueError):
        inspect_curve(dict(t, val=t["val"]+[[4, .2]]), 5)
    with pytest.raises(ValueError):
        inspect_curve(dict(t, val=t["val"][:-1]), 5)


def test_assignment():
    jobs = assignment("fit")
    assert len(jobs) == 120 and len(assignment("predict")) == 60
    assert sorted(x for g in GROUPS.values() for x in g) == sorted(NETS)
    for key in iso.DATA:
        for fold in range(10):
            assert len({d for k, i, _, d in jobs.values() if k == key and i == fold}) == 2
            assert not set(iso.names(key, fold, "fit")) & set(iso.names(key, fold, "score"))
