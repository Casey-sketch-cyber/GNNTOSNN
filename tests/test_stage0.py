import json
import subprocess
import sys

import pytest

from gnn2snn.stage0 import D15_VARIANT, ORIGINAL_COMMIT, configurations, eligible, summary


@pytest.mark.parametrize("folder", ["src", "scripts", "configs", "requirements"])
def test_full_guard(tmp_path, monkeypatch, folder):
    from scripts import train

    monkeypatch.chdir(tmp_path)
    subprocess.run(["git", "init", "-q"], check=True)
    path = tmp_path / folder
    path.mkdir()
    (path / "new").touch()
    monkeypatch.setattr(sys, "argv", ["train", "--full", "--config", "x", "--seed", "0",
                                     "--data", "x", "--output", "x"])
    for staged in (False, True):
        if staged:
            subprocess.run(["git", "add", folder], check=True)
        with pytest.raises(RuntimeError, match="未提交"):
            train.main()


def fake_result(root, cfg, seed, score, commit="abc", d15=False):
    folder = root / "teachers" / cfg.dataset / cfg.model
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"seed{seed}.json"
    row = dict(config=vars(cfg), commit=commit, mode="full", test_score=score, seed=seed)
    if d15:
        row.update(variant=D15_VARIANT, training_commit=commit, evaluation_commit=commit,
                   test_evaluations=1)
    file.write_text(json.dumps(row), encoding="utf-8")
    return file


def test_report_and_limits(tmp_path):
    for _, cfg in configurations():
        if cfg.node_task:
            assert eligible(cfg, 0.274) and not eligible(cfg, 0.27399)
        if cfg.dataset == "mnist-75":
            assert eligible(cfg, 0)
        for seed in cfg.seeds:
            fake_result(tmp_path, cfg, seed, 0.284 if cfg.node_task else 50)
    summary(tmp_path)
    text = (tmp_path / "summary.md").read_text(encoding="utf-8")
    assert text.count("未通过") == 12 and text.count("不设下限") == 3 and "| 通过 |" in text


def test_queue_and_timing(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend("scripts")
    import teachers
    import timing

    cases = list(configurations())
    assert sum(timing.direct_case(c) for _, c in cases) == 8
    monkeypatch.setattr(teachers, "ROOT", tmp_path)
    monkeypatch.setattr(teachers, "require_clean", lambda: None)
    monkeypatch.setattr(teachers, "revision", lambda: "abc")
    monkeypatch.setattr(teachers, "gpu_pids", lambda card: {999} if card == 1 else set())
    calls = []

    def no_wait(seconds):
        # 所有 12 次一次入队（单卡最多 8 个，另一张卡在本测试中被占用）。
        assert len(calls) >= 8

    monkeypatch.setattr(teachers.time, "sleep", no_wait)

    class Process:
        pid = 123

        def __init__(self, cmd, **kwargs):
            assert cmd[1] == "0"
            calls.append(cmd)
            cfg = dict(cases)[cmd[cmd.index("--config") + 1]]
            seed = int(cmd[cmd.index("--seed") + 1])
            assert cfg.model == "gin_plus"
            fake_result(tmp_path / "d15", cfg, seed, 0, d15=True)

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", Process)
    out = tmp_path / "d15"
    out.mkdir()
    with (out / "lock").open("w") as lock:
        teachers.run(tmp_path, tmp_path, lock)
        teachers.run(tmp_path, tmp_path, lock)
        assert len(calls) == 12
        marker = out / "teachers/mnist-sp/gin_plus/seed0.json"
        marker.rename(marker.with_suffix(".test-started.tmp"))
        with pytest.raises(RuntimeError, match="未完成"):
            teachers.run(tmp_path, tmp_path, lock)
    states = json.loads((out / "status.json").read_text())["jobs"]
    assert list(states.values()).count("done") == 11
    assert "test-interrupted" in states.values()
    assert len(calls) == 12


def test_d15_summary_never_falls_back(tmp_path):
    dest = tmp_path / "d15"
    for _, cfg in configurations():
        for seed in cfg.seeds:
            fake_result(tmp_path, cfg, seed, 0.284 if cfg.node_task else 99, ORIGINAL_COMMIT)
            if cfg.model == "gin_plus":
                fake_result(dest, cfg, seed, 10, "def", d15=True)
    summary(tmp_path)
    old = (tmp_path / "summary.md").read_bytes()
    summary(tmp_path, "def")
    assert (tmp_path / "summary.md").read_bytes() == old
    text = (dest / "summary.md").read_text(encoding="utf-8")
    assert text.count("未通过") == 2 and text.count("gin_plus | 10.00000") == 3
    assert text.count("不设下限") == 3
    file = dest / "teachers/mnist-75/gin_plus/seed0.json"
    doc = json.loads(file.read_bytes())
    for field, value in (("training_commit", "bad"), ("evaluation_commit", "bad"),
                         ("variant", "readout_l2"), ("test_evaluations", 2)):
        file.write_text(json.dumps({**doc, field: value}), encoding="utf-8")
        with pytest.raises(ValueError):
            summary(tmp_path, "def")
    file.unlink()
    with pytest.raises(FileNotFoundError):
        summary(tmp_path, "def")


def test_timing_warmup(monkeypatch):
    import torch
    from test_training import toy_data

    monkeypatch.syspath_prepend("scripts")
    import timing

    monkeypatch.setattr(timing, "exclusive", lambda: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 123)
    _, cfg = next(configurations())
    for direct in (False, True):
        result = timing.measure(cfg, toy_data()[:16], direct, torch.device("cpu"))
        times = result["seconds"]
        assert len(times) == (3 if direct else 4)
        assert result["mean_seconds"] == pytest.approx(sum(times[1:]) / (len(times) - 1))
