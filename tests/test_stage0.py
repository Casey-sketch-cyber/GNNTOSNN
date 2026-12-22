import json
import subprocess
import sys

import pytest

from gnn2snn.stage0 import configurations, eligible, summary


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


def fake_result(root, cfg, seed, score):
    folder = root / "teachers" / cfg.dataset / cfg.model
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"seed{seed}.json"
    file.write_text(json.dumps(dict(config=vars(cfg), commit="abc", mode="full",
                                    test_score=score, seed=seed)), encoding="utf-8")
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
    monkeypatch.setattr(teachers.time, "sleep", lambda seconds: None)
    calls = []

    class Process:
        pid = 123

        def __init__(self, cmd, **kwargs):
            assert cmd[1] == "0"
            calls.append(cmd)
            cfg = dict(cases)[cmd[cmd.index("--config") + 1]]
            seed = int(cmd[cmd.index("--seed") + 1])
            fake_result(tmp_path, cfg, seed, 0 if cfg.node_task else 99)

        def poll(self):
            return 0

    monkeypatch.setattr(subprocess, "Popen", Process)
    marker = fake_result(tmp_path, cases[0][1], 41, 0)
    marker.rename(marker.with_suffix(".test-started.tmp"))
    with (tmp_path / "lock").open("w") as lock:
        teachers.run(tmp_path, tmp_path, lock)
        teachers.run(tmp_path, tmp_path, lock)
    assert len(calls) == 14 * 4 + 1
    states = json.loads((tmp_path / "status.json").read_text())["jobs"]
    assert list(states.values()).count("blocked") == 3
    assert "test-interrupted" in states.values()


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
