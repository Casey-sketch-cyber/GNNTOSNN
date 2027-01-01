"""不读取历史数据或旧权重，用合成图复核冻结头、判定和存档。"""
import sys
import numpy as np
import pytest
import torch
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))

import readout_probe as probes
import readout_probe_audit as checks
import run_readout_probes as run
from batch_packed import synthetic
from direct_export import read
from gin_inputs import packed
from gin_noise_sources import lf
from gnn2snn.teachers.state import seed_all
from if_scale_model import Run as Old, build as old_model
from readout_data import OLD_REG
from readout_features import extract
from readout_model import Run, SEARCH, confirm, waves
from readout_ridge import fingerprint, hits


def test_locked_sources_and_jobs():
    assert lf(OLD_REG.parent/"frozen.json") == probes.HISTORIC
    assert read(checks.APPROVAL)["commit"] == probes.TRAIN
    assert not hasattr(run, "holdout")
    for same in (True, False):
        group = probes.tasks(confirm({t: [0, 0] if same else [20, 1] for t in SEARCH}, True))
        assert len(group) == len(set(group)) == (56 if same else 72)
        assert [probes.family(j) for j in group[:24]] == ["old"]*24
        for card in (0, 1):
            assert all(len({j.tag for j in w}) == 1 for w in waves(group, card))
    assert all(j.family == "gcn" and j.arm in ("A", "P", "C") for j in probes.historic())


def test_center_only_storage(tmp_path):
    j = Run("IL", 0, 0, 1111)
    assert probes.family(j) == "center"
    cache = dict(logits=np.eye(10), label=np.arange(10), m0=np.eye(10))
    obj = probes.center_record(cache, np.zeros(10), np.eye(10)*2)
    assert obj["after"] == 0 and obj["loss"] == 10 and obj["gain"] == 0
    checks.validate_center(obj, 10, 10)
    with pytest.raises(ValueError):
        checks.validate_center(dict(obj, gain=1), 10, 10)
    path = tmp_path/"test.npz"
    checksum = probes.save_arrays(path, cache)
    assert fingerprint(cache) == fingerprint(probes.load_arrays(path, checksum))
    with pytest.raises(ValueError):
        probes.load_arrays(path, "0"*64)
    with pytest.raises(FileExistsError):
        probes.save_arrays(path, cache)


@pytest.mark.parametrize("arm", ["A", "P", "C"])
def test_refitting_and_frozen_features(arm):
    j = Old("gcn-"+arm, 1011)
    seed_all(j.seed)
    device = torch.device("cpu")
    net = old_model(j, j.config()).eval()
    states = {k: v.clone() for k, v in net.state_dict().items()}
    r = extract(net, packed(synthetic(24, 2)), device, j.seed, "R", "old")
    v = extract(net, packed(synthetic(5, 3)), device, j.seed, "V", "old")
    a, wa = probes.refit(j, r, v, device, False, lambda: None, 2)
    b, wb = probes.refit(j, r, v, device, False, lambda: None, 2)
    assert a == b and fingerprint(wa) == fingerprint(wb)
    assert a["initial"] != a["trained"] and len(a["loss"]) == 2
    if j.steps:
        c, wc = probes.refit(j, r, v, device, True, lambda: None, 2)
        assert a["initial"] == c["initial"] and c["parameters"] == a["parameters"]
        assert a["shuffle"] == c["shuffle"] and fingerprint(wa) != fingerprint(wc)
    else:
        with pytest.raises(ValueError):
            probes.refit(j, r, v, device, True, lambda: None, 2)
    assert all(torch.equal(states[k], v) for k, v in net.state_dict().items())
    assert not net.training


def test_probe_arrays_roundtrip(tmp_path):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((60, 10))
    y = rng.integers(0, 10, 60)
    model, report = probes.fit(x, y, np.arange(50), np.arange(50, 60))
    arrays = {}
    probes.pack(arrays, "B", model)
    probes.pack(arrays, "T", model)
    path = tmp_path/"both.npz"
    stored = probes.load_arrays(path, probes.save_arrays(path, arrays))
    restored = probes.unpack(stored, "B")
    assert fingerprint(restored) == report["fingerprint"]
    np.testing.assert_array_equal(hits(model, x, y), hits(restored, x, y))
    record = probes.activity(dict(counts=np.ones((4, 4, 5), dtype=np.int64)*146,
                                  edge=np.zeros((4, 4, 11, 146))))
    checks.validate_activity(record, 4)
    record["edge_counts"][1][2] += 1
    with pytest.raises(ValueError):
        checks.validate_activity(record, 4)
