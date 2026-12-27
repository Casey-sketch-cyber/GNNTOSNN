"""模拟一个外折的所有方法，不依赖或读取任何研究样本。"""
import sys
from functools import partial
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from countgin import audit, learn
from countgin.base import digest, load_json, record, stamp
from countgin.features import kernel_library
from countgin.fit import fit_family
from countgin.schedule import GROUPS
from countgin.runtime import BINARIES, RUNTIME
from countgin.synthetic import synthetic


@pytest.fixture()
def fake_freeze(tmp_path, monkeypatch):
    lib = kernel_library(tmp_path)
    train, valid = synthetic("rb", 80, 9, 5420), synthetic("rb", 10, 8, 5421)
    train["y"] = np.arange(80) % 2
    valid["y"] = np.arange(10) % 2
    for item in (train, valid):
        for value in item.values():
            value.setflags(write=False)
    monkeypatch.setattr(learn, "fit_net", partial(learn.fit_net, epochs=2))
    monkeypatch.setattr(audit, "EPOCHS", 2)
    monkeypatch.setattr(audit, "FOLDS", (0,))
    monkeypatch.setattr(audit, "DATA", ("rb",))
    mock_env = {"distributions": {"torch": "2.10.0"}, "runtime": RUNTIME, "binaries": BINARIES}
    meta = {"packages": {}, "datasets": {"rb": {"split": {"fold_classes": [[5, 5]]*10}}}}
    monkeypatch.setattr(audit, "get_manifest", lambda _: meta)
    fake = {"rb/T0.npz": "train", "rb/V0.npz": "valid"}
    monkeypatch.setattr(audit, "sources", lambda *_: fake)
    jobs = {"rb-0-"+f: ("rb", 0, f, None if f == "cpu" else 0) for f in ("cpu", *GROUPS)}
    monkeypatch.setattr(audit, "assignment", lambda _: jobs)
    record(tmp_path/"start.json", {"version": "demo", "jobs": jobs, "manifest": audit.MANIFEST,
                                   "closed": audit.CLOSED, "started": stamp(), "kernel": digest(lib),
                                   "environment": mock_env})
    for unit, (key, _, family, device) in jobs.items():
        path = tmp_path/unit
        path.mkdir()
        start = stamp()
        info = fit_family(path, key, family, {"T": train, "V": valid}, lib,
                          device="cuda" if torch.cuda.is_available() else "cpu")
        record(path/"receipt.json", dict(info, device=device, start=start, finish=stamp(), unit=unit,
                                         version="demo", inputs=fake, opened=sorted(fake),
                                         environment=dict(mock_env, binaries=None)))
    receipt, complete = audit.audit_run(tmp_path, tmp_path, "demo")
    record(tmp_path/"freeze.json", complete)
    return receipt, complete, train


def test_freeze_and_reject_change(tmp_path, fake_freeze):
    receipt, complete, _ = fake_freeze
    assert receipt["totals"]["rb"] == {"net_screen": 60, "net_final": 45, "classic": 24, "models": 51}
    assert complete == load_json(tmp_path/"freeze.json")
    path = tmp_path/"rb-0-sum"/"gind.lock"
    path.write_text('{"selected":5,"models":[]}', encoding="utf8")
    with pytest.raises(ValueError):
        audit.audit_run(tmp_path, tmp_path, "demo")
