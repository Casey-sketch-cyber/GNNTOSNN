"""04n 匿名压力记录。只模拟采样，无真实设备调用。"""
import json
import sys

import pytest
from conftest import ROOT
from test_if_scale_receipts import make_simulation, write

sys.path.insert(0, str(ROOT/"scripts"))

from direct_export import read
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
