"""只用合成压力记录检验 04o 归档和拒绝条件。"""
import json
import sys

import pytest
from conftest import ROOT
from test_readout_receipts import save

sys.path.insert(0, str(ROOT/"scripts"))

import readout_pressure as pressure
from direct_export import read
from readout_model import screen


def pressure_sample(root, monkeypatch):
    jobs = screen()[:2]
    done = dict(frozen_ns=1000)
    save(root/"frozen.json", done)
    monkeypatch.setattr(pressure, "verified", lambda r, c: done)
    monkeypatch.setattr(pressure, "registration", lambda r, c, phase: (
        [jobs[0 if phase == "screen" else 1]], dict(start_ns=1)))
    for card, job in enumerate(jobs):
        save(root/"training"/(job.key+".json"), dict(epochs=23))
        for i, (stage, epoch) in enumerate((("start", 0), ("epoch", 20), ("reload", 23), ("end", 23))):
            start = 10*(i+1)
            point = dict(ns=start+2, free=30000, sm=0., loads=0, ratio=None)
            checks = ([dict(point, ns=start+1, sm=35., loads=1024), dict(point, sm=25., loads=8192,
                       ratio=1.5, free=16384)] if card == 1 and i == 1 else [point])
            name = f"{job.key}-{stage}-{epoch}.json"
            save(root/"pressure"/name, dict(card=card, key=job.key, stage=stage, epoch=epoch,
                 begin_ns=start, end_ns=start+3, checks=checks, reason=None))
    return root/"pressure"/(jobs[1].key+"-epoch-20.json")


@pytest.mark.parametrize("issue", ["missing", "extra", "pause", "busy", "memory", "slow"])
def test_pressure_audit(tmp_path, monkeypatch, issue):
    path = pressure_sample(tmp_path, monkeypatch)
    result = pressure.summarize(tmp_path, "a"*40)
    assert result["events"] == 8 and result["cards"][1]["external_samples"] == 2
    assert result["cards"][1]["rechecked"] == 1 and result["cards"][0]["external_samples"] == 0
    if issue == "missing":
        path.rename(tmp_path/"excluded.json")
    elif issue == "extra":
        save(path.parent/"other.json", read(path))
    elif issue == "pause":
        (tmp_path/"pause0").touch()
    else:
        r = read(path)
        r["checks"][-1].update({"busy": dict(sm=25.1), "memory": dict(free=16383),
                                "slow": dict(ratio=1.501)}[issue])
        path.write_text(json.dumps(r), encoding="utf8")
    with pytest.raises((ValueError, FileNotFoundError)):
        pressure.summarize(tmp_path, "a"*40)
