import json

import pytest

from gnn2snn.stage0 import configurations
from scripts.budget import budget, measured


def test_measured_rejects_wrong_warmup():
    part = dict(seconds=[6, 1, 2, 3], mean_seconds=2, peak_allocated_bytes=100)
    assert measured(part, 4) == 2
    with pytest.raises(ValueError):
        measured(part, 3)
    with pytest.raises(ValueError):
        measured({**part, "mean_seconds": 3}, 4)


def test_budget_uses_all_seeds_and_matches_training(tmp_path):
    # 人造计时让每个教师种子的净训练平均为 1 小时，T=4 的原型为 3 小时。
    timing = []
    for path, cfg in configurations():
        meta = dict(commit="abc", gpu="gpu", versions={}, config_sha256="cfg",
                    archive_sha256="data", config_path=path.as_posix(), config=vars(cfg))
        folder = tmp_path / "teachers" / cfg.dataset / cfg.model
        folder.mkdir(parents=True)
        for seed, n in zip(cfg.seeds, (1, 2, 2, 3), strict=True):
            run = dict(**meta, mode="full", seed=seed, test_score=0.5, epochs=n, history=[{}] * n)
            (folder / f"seed{seed}.json").write_text(json.dumps(run), encoding="utf-8")
        row = dict(**meta, mode="timing", seed=cfg.seeds[0],
                   teacher=dict(seconds=[9999, 1800, 1800, 1800], mean_seconds=1800,
                                peak_allocated_bytes=1))
        if (cfg.dataset in ("mnist-sp", "cifar10-sp") and cfg.model != "mlp"
                and (not cfg.plus or cfg.dataset == "cifar10-sp")):
            row.update(direct_t4=dict(seconds=[9999, 5400, 5400], mean_seconds=5400,
                                      peak_allocated_bytes=2), ratio=3)
        timing.append(row)
    file = tmp_path / "timing.json"
    file.write_text(json.dumps(timing), encoding="utf-8")
    hours = budget(tmp_path)
    assert hours["标准档教师"] == 24
    assert hours["MLP 对照"] == 8
    assert hours["强档教师"] == 16
    assert hours["MNIST-75 教师"] == 12
    assert hours["PascalVOC-SP 教师"] == 4
    assert hours["三种建图的 GIN 教师"] == 12
    assert hours["直接训练 GCN、GIN"] == 96
    assert hours["直接训练 MoNet"] == hours["直接训练 GCN+、GIN+"] == 12
    assert sum(hours.values()) == 64 + 12 + 120 + 50
    timing[0]["commit"] = "other"
    file.write_text(json.dumps(timing), encoding="utf-8")
    with pytest.raises(ValueError):
        budget(tmp_path)
