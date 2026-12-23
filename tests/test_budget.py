import json

import pytest

from gnn2snn.stage0 import D15_VARIANT, ORIGINAL_COMMIT, configurations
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
        meta = dict(commit=ORIGINAL_COMMIT, gpu="gpu", versions={}, config_sha256="cfg",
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
    # 新版只重测 3 个教师和 1 个 T=4，设这四项的耗时都翻倍。
    new = []
    for row in timing:
        if row["config"]["model"] != "gin_plus":
            continue
        item = {**row, "commit": "new", "variant": D15_VARIANT}
        for kind in ("teacher", "direct_t4"):
            if kind in item:
                item[kind] = {**item[kind], "seconds": [2 * s for s in row[kind]["seconds"]],
                              "mean_seconds": 2 * row[kind]["mean_seconds"]}
        new.append(item)
        src = tmp_path / "teachers" / row["config"]["dataset"] / "gin_plus"
        dest = tmp_path / "d15/teachers" / row["config"]["dataset"] / "gin_plus"
        dest.mkdir(parents=True)
        for old in src.glob("*.json"):
            report = json.loads(old.read_bytes())
            report.update(commit="new", training_commit="new", evaluation_commit="new",
                          variant=D15_VARIANT, test_evaluations=1)
            (dest / old.name).write_text(json.dumps(report), encoding="utf-8")
    new_file = tmp_path / "d15/timing.json"
    new_file.write_text(json.dumps(new), encoding="utf-8")
    updated = budget(tmp_path, "new")
    assert updated["强档教师"] == 24 and updated["MNIST-75 教师"] == 16
    assert updated["直接训练 GCN+、GIN+"] == 18
    assert sum(updated.values()) == sum(hours.values()) + 18
    for invalid in [new[:-1], new + [new[0]], [{**new[0], "commit": ORIGINAL_COMMIT}, *new[1:]]]:
        new_file.write_text(json.dumps(invalid), encoding="utf-8")
        with pytest.raises(ValueError):
            budget(tmp_path, "new")
    timing[0]["commit"] = "other"
    file.write_text(json.dumps(timing), encoding="utf-8")
    with pytest.raises(ValueError):
        budget(tmp_path)
