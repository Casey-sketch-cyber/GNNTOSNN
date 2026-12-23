"""04b 的预检、计时互斥和中断。合成图不接触真实数据。"""
import hashlib
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture
def guard(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import direct_guard
    return direct_guard


def test_reject_wrong_import_and_versions(guard, monkeypatch, tmp_path):
    monkeypatch.setattr(guard, "require_clean", lambda: None)
    monkeypatch.setattr(guard, "versions", lambda: {"torch": "a"})
    guard.require_versions({"torch": "a"}, {"torch": "a"})
    for old, new in (("a", "b"), ("b", "a"), ("b", "b")):
        with pytest.raises(RuntimeError, match="版本"):
            guard.require_versions({"torch": old}, {"torch": new})
    monkeypatch.setitem(sys.modules, "__main__", SimpleNamespace(__file__=str(Path.cwd()/"scripts/cli.py")))
    monkeypatch.setitem(sys.modules, "gnn2snn", SimpleNamespace(__file__=str(tmp_path/"stale.py")))
    with pytest.raises(RuntimeError, match="导入来源"):
        guard.check_sources()


def test_refuse_other_root_or_frozen_hash(guard, monkeypatch, tmp_path):
    monkeypatch.setattr(guard, "personal_dir", lambda: tmp_path)
    monkeypatch.setattr(os, "getuid", lambda: tmp_path.stat().st_uid, raising=False)
    frozen, commit = "b"*64, "f"*40
    root = tmp_path / ("gnntosnn-formal-" + frozen[:9])
    root.mkdir()
    (root / "commit").write_text(commit)
    with pytest.raises(FileNotFoundError):
        guard.registry(root, frozen, commit)
    guard.registry(root, frozen, commit, create=True)
    guard.registry(root, frozen, commit)
    with pytest.raises(FileExistsError):
        guard.registry(root, frozen, commit, create=True)
    for path, digest, rev in ((tmp_path, frozen, commit), (root, frozen, "a"*40),
                              (root, frozen[:9] + "a"*55, commit)):
        with pytest.raises(ValueError):
            guard.registry(path, digest, rev)
    other = tmp_path / "gnntosnn-formal-aaaaaaaaa"
    other.mkdir()
    (other / "commit").write_text(commit)
    with pytest.raises(FileExistsError):
        guard.registry(other, "a"*64, commit, create=True)


@pytest.mark.skipif(os.name != "posix", reason="Linux 服务器的 flock")
def test_parallel_exclusive_timing(guard, tmp_path):
    lock = guard.held_locks
    with lock(tmp_path, "timing", 1):
        for mode in ("timing", "train"):
            with pytest.raises(BlockingIOError), lock(tmp_path, mode, 2):
                pytest.fail()
    with lock(tmp_path, "train", 2), lock(tmp_path, "train", 3):
        for mode in ("timing", "train"):
            with pytest.raises(BlockingIOError), lock(tmp_path, mode, 2):
                pytest.fail()


def test_disk_and_processed_files(guard, tmp_path, monkeypatch):
    ds = "mnist-sp"
    root = tmp_path / "MNIST"
    for folder in ("raw", "processed"):
        (root / folder).mkdir(parents=True)
    (root / "raw/MNIST_v2.pt").write_bytes(b"x")
    for split in ("train", "val", "test"):
        dest = root / "processed" / f"{split}_data.pt"
        dest.write_bytes(b"x")
    monkeypatch.setattr(guard.shutil, "disk_usage", lambda p: SimpleNamespace(free=2**30))
    guard.check_storage(tmp_path, ds, tmp_path)
    dest.write_bytes(b"")
    with pytest.raises(FileNotFoundError, match="test_data"):
        guard.check_storage(tmp_path, ds, tmp_path)
    dest.write_bytes(b"x")
    monkeypatch.setattr(guard.shutil, "disk_usage", lambda p: SimpleNamespace(free=0))
    with pytest.raises(OSError, match="空间"):
        guard.check_storage(tmp_path, ds, tmp_path)


def test_timing_ownership_and_cpu_settings(guard, monkeypatch):
    monkeypatch.setattr(guard.subprocess, "check_output", lambda *a, **kw: "0, GPU-a\n1, GPU-b\n")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a")
    monkeypatch.setattr(guard, "gpu_pids", lambda c: {7} if c == "GPU-a" else set())
    with pytest.raises(RuntimeError, match="其他计算进程"):
        guard.check_card(timing=True)
    monkeypatch.setattr(guard, "gpu_pids", lambda c: set())
    assert guard.check_card(timing=True) == {"card": 0, "other_processes": 0}
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        monkeypatch.setenv(k, "1")
    monkeypatch.setattr(torch, "get_num_threads", lambda: 1)
    assert guard.thread_counts() == guard.THREADS
    monkeypatch.setenv("MKL_NUM_THREADS", "2")
    with pytest.raises(RuntimeError, match="线程"):
        guard.thread_counts()


def test_timing_attempt_not_automatically_retried(guard, tmp_path):
    case = SimpleNamespace(key=Path("example"))
    path, rec, old = guard.begin_attempt(tmp_path, case)
    assert rec["index"] == 1 and old == []
    rec["seconds"] = [9., 4.]
    guard.write_record(path, rec, update=True)
    with pytest.raises(RuntimeError, match="不能自动重测"):
        guard.begin_attempt(tmp_path, case)
    verdict = dict(reviewed=["Codex", "Claude", "Gemini"],
                   sha256=hashlib.sha256(path.read_bytes()).hexdigest(), reason="slow")
    reason = path.with_name("reject-001.json")
    guard.write_record(reason, verdict)
    with pytest.raises(ValueError):
        guard.begin_attempt(tmp_path, case)
    verdict["reason"] = "interruption"
    guard.write_record(reason, verdict, update=True)
    new, state, old = guard.begin_attempt(tmp_path, case)
    assert new != path and state["index"] == 2 and old[0]["attempt"] == rec
    guard.check_rejection(1, rec, verdict)
    with pytest.raises(ValueError):
        guard.check_rejection(1, {**rec, "status": "complete"}, verdict)


def test_callback_same_weights_and_recovers(guard, monkeypatch, tmp_path):
    from test_training import toy_data
    from gnn2snn.teachers import train as engine

    file = Path("configs/mnist-sp/gcn.json")
    calls = []
    graph = toy_data()[:8]

    def fake_data(data, dataset, split):
        calls.append(split)
        return graph

    monkeypatch.setattr(engine, "load_split", fake_data)
    monkeypatch.setattr(engine, "should_stop", lambda cfg, epoch, lr, elapsed: epoch == 2)
    kw = dict(full=True, direct=dict(factor=1., steps=4, kind="IF", threshold=1.))
    device = torch.device("cpu")

    def fit(root, **options):
        return engine.fit(file, tmp_path, root, 41, device, results=root / "reports", **kw, **options)

    base, protected = tmp_path/"base", tmp_path/"protected"
    first = fit(base)
    checked = fit(protected, before_test=lambda: calls.append("check"))
    assert calls[-2:] == ["check", "test"]
    assert first["selected_epoch"] == checked["selected_epoch"]
    for a, b in zip(first["history"], checked["history"], strict=True):
        assert all(a[k] == b[k] for k in a if not k.endswith("seconds"))
    for name in ("test_score", "test_loss", "val_score"):
        assert first[name] == checked[name]
    left, right = (torch.load(root / first["weights_file"], weights_only=True)
                   for root in (base, protected))
    assert left.keys() == right.keys() and all(torch.equal(left[k], right[k]) for k in left)

    def fail():
        raise OSError("磁盘不足")

    stalled = tmp_path / "interrupted"
    calls.clear()
    with pytest.raises(OSError, match="磁盘不足"):
        fit(stalled, before_test=fail)
    assert "test" not in calls and not list(stalled.rglob("test-claim.json"))
    assert len(list(stalled.rglob("checkpoint.pt"))) == 1
    saved = fit(stalled, resume=True, before_test=lambda: calls.append("safe"))
    assert calls[-2:] == ["safe", "test"] and calls.count("test") == 1
    claim, = stalled.rglob("test-claim.json")
    assert json.loads(claim.read_bytes())["weights_sha256"] == saved["weights_sha256"]
    with pytest.raises(FileExistsError):
        fit(stalled, resume=True)


@pytest.mark.parametrize("when", ["loading", "during", "publishing"])
def test_interrupted_after_claim_never_recalls(guard, tmp_path, monkeypatch, when):
    from test_training import toy_data
    from gnn2snn.teachers import train as engine

    calls = []
    graph = toy_data()[:8]
    true_pass, durable = engine.epoch_pass, engine._durable

    def load(data, dataset, split):
        calls.append(split)
        if split == "test" and when == "loading":
            raise OSError("中断")
        return graph

    def epoch(*args, **kwargs):
        if calls[-1] == "test" and when == "during":
            raise OSError("中断")
        return true_pass(*args, **kwargs)

    def sync(path):
        if when == "publishing" and path.name.endswith(".json.tmp"):
            raise OSError("中断")
        durable(path)

    monkeypatch.setattr(engine, "load_split", load)
    monkeypatch.setattr(engine, "epoch_pass", epoch)
    monkeypatch.setattr(engine, "should_stop", lambda *args: True)
    monkeypatch.setattr(engine, "_durable", sync)
    disk = tmp_path / "job"

    def run(resume):
        return engine.fit(Path("configs/mnist-sp/gcn.json"), tmp_path, disk, 41, torch.device("cpu"),
                          full=True, results=disk / "reports", resume=resume, before_test=lambda: None,
                          direct=dict(steps=4, factor=1., kind="IF", threshold=1.))

    with pytest.raises(OSError, match="中断"):
        run(False)
    assert len(list(disk.rglob("test-claim.json"))) == 1
    assert len(list(disk.rglob("*.test-started.tmp"))) == int(when != "loading")
    assert len(list(disk.rglob("*.json.tmp"))) == int(when == "publishing")
    with pytest.raises(FileExistsError):
        run(True)
    assert calls.count("test") == 1
