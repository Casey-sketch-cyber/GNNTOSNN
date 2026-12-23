import json
from pathlib import Path

import pytest
import torch
from test_training import toy_data

from gnn2snn.teachers import train
from scripts import diagnose
from scripts import paired_validation as pv


def test_direction_and_denominator():
    original = torch.tensor([True, True, False, False, False])
    changed = torch.tensor([True, False, True, True, False])
    assert pv.paired(original, changed) == dict(
        both_correct=1, both_wrong=1, gained=2, lost=1, delta_pp=20
    )
    with pytest.raises(ValueError):
        pv.paired(original, changed[:-1])
    with pytest.raises(ValueError):
        pv.paired(original, changed.long())


def test_validate_whole_seed_group(monkeypatch, tmp_path):
    graphs = toy_data()[:32]
    # 用读出层数为 2 且结构未改的 GCN+ 构造历史配对数据。
    cfg = Path("configs/cifar10-sp/gcn_plus.json")
    for graph in graphs:
        graph.x = torch.nn.functional.pad(graph.x, (0, 2))
    monkeypatch.setattr(pv.Config, "epochs", property(lambda self: 1))
    monkeypatch.setattr(train, "load_split", lambda *args: graphs)
    monkeypatch.setattr(diagnose, "load_split", lambda *args: graphs)
    results = tmp_path / "results"
    for seed in range(4):
        train.fit(cfg, tmp_path, tmp_path, seed, torch.device("cpu"), full=True, results=results)
        diagnose.run(cfg, tmp_path, tmp_path, seed, "readout_l2", torch.device("cpu"))

    calls = []

    def validate(path, dataset, split):
        calls.append(split)
        assert split == "val"
        return graphs

    monkeypatch.setattr(pv, "load_split", validate)
    args = (cfg, tmp_path, results, tmp_path, ["readout_l2"])
    report = pv.compare(*args)
    assert calls == ["val"]
    assert [r["seed"] for r in report["rows"]] == list(range(4))
    counts = report["summary"]["readout_l2"]["correct_count_changes"]
    assert sum(counts.values()) == len(graphs)
    net = 0
    for row in report["rows"]:
        change = row["readout_l2"]
        keys = ("both_correct", "both_wrong", "gained", "lost")
        assert sum(change[k] for k in keys) == len(graphs)
        net += change["gained"] - change["lost"]
        assert change["cpu64_percent"] - row["baseline"]["cpu64_percent"] == change["delta_pp"]
    assert net == sum(int(k) * v for k, v in counts.items())
    file = tmp_path / "diagnostics/readout_l2/cifar10-sp/gcn_plus/seed0/result.json"
    doc = json.loads(file.read_bytes())
    doc["history"][0]["lr"] *= 2
    file.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="配方"):
        pv.compare(*args)
    doc["test_score"] = 0
    file.write_text(json.dumps(doc), encoding="utf-8")
    with pytest.raises(ValueError, match="测试"):
        pv.compare(*args)
    file.unlink()
    with pytest.raises(FileNotFoundError):
        pv.compare(*args)
