"""04n 匿名压力记录。只模拟采样，无真实设备调用。"""
import json
import sys

import pytest
from conftest import ROOT
from test_if_scale_receipts import make_simulation, write

sys.path.insert(0, str(ROOT/"scripts"))

from direct_export import read
import if_scale_pressure as pressure
from if_scale_model import jobs
from if_scale_pressure import summarize


def test_pressure_summary(tmp_path):
    commit = make_simulation(tmp_path, True)
    seen = None
    for job in jobs(True):
        for stage, epoch, stamp in (("start", 0, 50), ("reload", 2, 1500), ("end", 2, 1600)):
            card = (job.seed-1) % 2
            point = dict(ns=stamp+1, sm=0., free=51200, loads=0, ratio=None)
            checks = [point]
            path = tmp_path/"pressure"/f"{job.key}-{stage}-{epoch}.json"
            if card and seen is None:
                checks = [dict(point, sm=56., loads=5142), dict(point, sm=10., loads=4890)]
                seen = path
            write(path, dict(card=card, key=job.key, stage=stage, epoch=epoch,
                             begin_ns=stamp, end_ns=stamp+2, reason=None, checks=checks))
    summary = summarize(tmp_path, commit)
    assert summary["events"] == 360
    assert summary["cards"][0]["external_samples"] == 0
    assert summary["cards"][1]["rechecked"] == 1
    assert summary["cards"][1]["external_samples"] == 2
    event = read(seen)
    event["checks"][-1]["loads"] = 8193
    seen.write_text(json.dumps(event), encoding="utf8")
    with pytest.raises(ValueError, match="放行条件"):
        summarize(tmp_path, commit)


def test_every_twenty_epochs(tmp_path, monkeypatch):
    job, second = jobs(True)[:2]
    monkeypatch.setattr(pressure, "registration", lambda *a: {"start_ns": 5, "with_g": True})
    monkeypatch.setattr(pressure, "verified", lambda *a: {"frozen_ns": 800})
    monkeypatch.setattr(pressure, "jobs", lambda g: [job, second])
    write(tmp_path/"frozen.json", {})
    write(tmp_path/"training"/(job.key+".json"), {"epochs": 40})
    write(tmp_path/"training"/(second.key+".json"), {"epochs": 40})
    for idx, (stage, epoch) in enumerate([("start", 0), ("epoch", 20), ("epoch", 40),
                                           ("reload", 40), ("end", 40)]):
        begin = 10+idx*10
        path = tmp_path/"pressure"/f"{job.key}-{stage}-{epoch}.json"
        write(path, dict(card=0, stage=stage, key=job.key, epoch=epoch, begin_ns=begin,
                         end_ns=begin+2, reason=None, checks=[
                             dict(sm=0., loads=0, free=22000, ratio=1., ns=begin+1)]))
        write(tmp_path/"pressure"/f"{second.key}-{stage}-{epoch}.json",
              dict(read(path), card=1, key=second.key))
    assert summarize(tmp_path, "e"*40)["events"] == 10
    event = tmp_path/"pressure"/(job.key+"-epoch-20.json")
    record = read(event)
    record["epoch"] = 21
    event.write_text(json.dumps(record), encoding="utf8")
    with pytest.raises(ValueError, match="记录错位"):
        summarize(tmp_path, "e"*40)
