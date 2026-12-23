"""覆盖调参导出的失败路径，固定输入取自已公开的首轮候选。"""
import json
from pathlib import Path

import pytest
from gnn2snn.config import Config
from gnn2snn.direct_train.records import TUNING_COMMIT, check_report


@pytest.fixture
def records(monkeypatch):
    from conftest import ROOT

    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import direct_export

    path = Path("configs/mnist-sp/gcn.json")
    trials = json.loads((ROOT / "results/direct/tuning.json").read_bytes())["mnist-sp/gcn"]["trials"]
    return direct_export, path, Config.load(path), trials


def test_snapshot_is_not_frozen(records):
    module, path, cfg, trials = records
    first = dict(list(trials.items())[:1])
    module.validate_trials(path, cfg, first, None, snapshot=True)
    with pytest.raises(ValueError, match="缺少候选"):
        module.validate_trials(path, cfg, first, None)
    with pytest.raises(ValueError, match="多余记录"):
        module.validate_trials(path, cfg, dict(list(trials.items())[1:2]), None, snapshot=True)


@pytest.mark.parametrize("field", ["commit", "test_loss", "lr", "selection", "seed", "parameter", "nested", "gpu"])
def test_reject_tampering(records, field):
    _, path, cfg, trials = records
    row = trials["1.0-1.0-IF"]
    setting = dict(row["direct"])

    def check():
        check_report(row, path, cfg, 41, setting, tuning=True, commit=TUNING_COMMIT)

    check()
    if field == "lr":
        row["history"][1]["lr"] *= 2
    elif field == "selection":
        row["selected_epoch"] += 1
    elif field == "nested":
        row["history"][1]["test_score"] = 50.
    elif field == "parameter":
        row["direct"]["threshold"] *= 2
    else:
        row[field] = 0
    with pytest.raises(ValueError):
        check()


def test_timing_excludes_warmup(records):
    module, _, _, _ = records
    rows = module.read(Path("results/direct/tuning.json"))
    speed = module.read(Path("results/direct/speed.json"))
    module.validate_public(rows, speed, snapshot=True)
    speed[0]["joint"]["mean_seconds"] = speed[0]["joint"]["seconds"][0]
    with pytest.raises(ValueError, match="预热轮"):
        module.validate_public(rows, speed, snapshot=True)
