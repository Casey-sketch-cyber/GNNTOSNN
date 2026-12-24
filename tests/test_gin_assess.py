"""04e 一次性评测的故障注入。用合成数据或假报告，绝不加载 CIFAR 图。"""
import json
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture
def mod(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import gin_assess
    import gin_audit
    import gin_study
    torch.set_num_threads(1)
    return gin_assess, gin_audit, gin_study


def mock_report(k=5000):
    hits = np.arange(10000) < k
    return dict(n=10000, test_evaluations=1, loss=.5, seconds=1.,
                order_hash="f"*64, data_sha256="e"*64, correct_bits=np.packbits(hits).tobytes().hex(),
                correct=k, accuracy=k/100)


def test_evaluation_refuses_occupied_card(monkeypatch, mod):
    server, _, _ = mod
    monkeypatch.setattr(server.guard, "check_card", lambda: {"card": 1, "other_processes": 0})
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda: "NVIDIA RTX 6000D")
    active = {server.os.getpid()}
    monkeypatch.setattr(server.guard, "gpu_pids", lambda card: active if card == 1 else set())
    assert server.empty_card() == 1
    active.add(server.os.getpid()+1)
    with pytest.raises(RuntimeError, match="空闲"):
        server.empty_card()


def test_evaluation_interrupt_is_terminal(mod, tmp_path):
    server, audit, _ = mod
    root = tmp_path / "blocked"
    calls = []

    def interrupted():
        assert (root / "claim.json").exists() and (root / "started").exists()
        calls.append(True)
        raise RuntimeError("simulated evaluation interruption")

    with pytest.raises(RuntimeError):
        server.once(root, {"key": "blocked"}, interrupted)
    with pytest.raises(FileExistsError):
        server.once(root, {"key": "blocked"}, interrupted)
    assert len(calls) == 1 and not (root / "report.json").exists()
    proof = {"key": "finished"}
    place = tmp_path / "finished"
    server.once(place, proof, mock_report)
    with pytest.raises(FileExistsError):
        server.once(place, proof, interrupted)
    assert not (place / "started").exists()
    row = server.read(place / "report.json")
    assert audit.check_test(row, proof).sum() == 5000
    for diff in (dict(key="fake"), dict(correct=4999), dict(test_evaluations=2),
                 dict(accuracy=50.1), dict(correct_bits="0"*2500), dict(loss=float("nan"))):
        with pytest.raises(ValueError):
            audit.check_test(row | diff, proof)


def test_synthetic_predict_one_pass(mod):
    server, audit, _ = mod
    class Batch:
        def __init__(self, size):
            self.y = torch.arange(size) % 10

        def to(self, device, non_blocking):
            return self

    seen = []

    def model(batch):
        seen.append(len(batch.y))
        logits = torch.zeros(len(batch.y), 10)
        logits[:, 2] = 8.
        return logits

    row = server.predict(model, [Batch(9990), Batch(10)], torch.device("cpu"))
    bits = audit.check_test(row | {"data_sha256": "d"*64}, {})
    assert row["accuracy"] == 10 and seen == [9990, 10]
    assert np.array_equal(bits, np.arange(10000) % 10 == 2)


def test_complete_and_tamper(mod, tmp_path):
    server, audit, study = mod
    jobs = [study.Job("gin-a", 1, i, 0) for i in (801, 802)]
    tests = {j.key: j for j in jobs}
    rows = {j.key: dict(weights_sha256="a"*64) for j in jobs}
    for key, job in tests.items():
        folder = tmp_path / "evaluation" / key
        server.once(folder, audit.claim(job, rows[key], "abcd", "ef"), mock_report)
    res, _ = audit.audit_tests(tmp_path, tests, rows, "abcd", "ef")
    assert len(res) == 2
    with pytest.raises(FileExistsError):
        server.ensure_empty(tmp_path)
    with pytest.raises(ValueError):
        audit.audit_tests(tmp_path, tests, rows, "different", "ef")
    file = folder / "report.json"
    file.write_text(json.dumps(server.read(file) | {"order_hash": "7"*64}), encoding="utf8")
    with pytest.raises(ValueError, match="顺序"):
        audit.audit_tests(tmp_path, tests, rows, "abcd", "ef")
    (folder / "started").touch()
    with pytest.raises(ValueError, match="未完成"):
        audit.audit_tests(tmp_path, tests, rows, "abcd", "ef")


def test_inventory_no_unexpected_files(mod, tmp_path, monkeypatch):
    _, audit, study = mod
    from gin_fair import schedule
    fake = lambda job: 80 if job.index == 2 else 51
    rows = {}
    expected = {}
    (tmp_path/"training").mkdir()
    (tmp_path/"timing").mkdir()
    for arm in study.ARMS:
        for phase in ("screen", "final", "base", "best", "extra", "sweep"):
            if phase == "extra" and arm != "gin-a" or phase == "sweep" and arm.endswith("-a"):
                continue
            for j in schedule(arm, phase, fake):
                expected[j.key] = j
        item = dict(arm=arm, seconds=[1., 1., 1., 1.], nominal_seconds=1., card=0, peak_bytes=1,
                    commit=audit.TRAIN, seed=799, control=study.control(arm))
        (tmp_path / "timing" / (arm+".json")).write_text(json.dumps(item),encoding="utf8")
    for k, j in expected.items():
        rows[k] = dict(shuffle=["a"], epochs=1, weights_sha256=study.content_hash(k),
                       init=str(j.seed), parameters=45, val_score=fake(j),
                       versions=audit.read(audit.RESULTS/"inputs.json")["versions"])
        (tmp_path / "training" / (k+".json")).write_text(json.dumps(rows[k]), encoding="utf8")
    monkeypatch.setattr(audit, "score_reader", lambda root, commit: fake)
    monkeypatch.setattr(audit, "read_row", lambda root, job, commit: rows[job.key])
    manifest, allrows, tests = audit.inventory(tmp_path)
    assert set(allrows) == set(expected)
    assert len(tests) == 2*2*(6+5) + 8
    assert all(j.stage == "confirm" for j in tests.values())
    assert manifest["selected"] == {**dict.fromkeys(study.ARMS, 2), "extra": 2}
    for key in expected:
        (tmp_path / "models" / key).mkdir(parents=True)
    audit.inventory(tmp_path, lambda *args: None)
    (tmp_path / "models" / "unexpected").mkdir()
    with pytest.raises(ValueError, match="服务器模型目录"):
        audit.inventory(tmp_path, lambda *args: None)
    rows[next(iter(rows))]["init"] = "bad"
    with pytest.raises(ValueError, match="初始"):
        audit.inventory(tmp_path)
    (tmp_path / "training" / "extra.json").touch()
    with pytest.raises(ValueError, match="多余"):
        audit.inventory(tmp_path)


@pytest.mark.parametrize("inside", [False, True])
def test_resume_only_absent_after_interruption(mod, tmp_path, monkeypatch, inside):
    """在第二项建目录前、读取途中分别中断，确认第一、三项恰好测一次。"""
    server, audit, study = mod
    jobs = [study.Job("gin-a", 1, i, 0) for i in (801, 802, 803)]
    tests = {j.key: j for j in jobs}
    rows = {j.key: dict(weights_sha256=study.content_hash(j.key)) for j in jobs}
    data = tmp_path / "artificial"
    path = data / "CIFAR10" / "processed" / "test_data.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"dummy input; tests never load real images")
    stamp = server.test_stamp(path)
    manifest = {"artificial": True}
    server.guard.write_record(tmp_path / "freeze.json", dict(commit="ef", manifest=manifest, test_stamp=stamp))
    seal = audit.check_freeze(tmp_path, manifest, "ef", stamp)
    assert audit.check_freeze(tmp_path, manifest, "ef") == seal
    with pytest.raises(ValueError):
        audit.check_freeze(tmp_path, manifest, "ef", stamp+"1")
    calls, restored = [], []
    original = server.sha256

    def digest(p):
        if p == path:
            place = tmp_path / "evaluation" / restored[-1]
            assert (place / "claim.json").exists() and (place / "started").exists()
        return original(p)

    def restore(root, job, row):
        restored.append(job.key)
        if not inside and len(restored) == 2:
            raise InterruptedError
        return torch.nn.Identity()  # 无参数，不会申请 CUDA 显存

    def load(*args):
        calls.append(restored[-1])
        if inside and len(calls) == 2:
            raise InterruptedError

    monkeypatch.setattr(server, "sha256", digest)
    monkeypatch.setattr(server, "empty_card", lambda: 1)
    monkeypatch.setattr(server, "restore", restore)
    monkeypatch.setattr(server.guard, "check_storage", lambda *args: None)
    monkeypatch.setattr(server, "registry", lambda *args: tmp_path)
    monkeypatch.setattr(server, "load_split", load)
    monkeypatch.setattr(server, "make_loader", lambda *args: None)
    monkeypatch.setattr(server, "predict", lambda *args: mock_report())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    args = (tmp_path, tests, rows, seal, "ef")
    run = (*args, tmp_path, data, stamp)
    with pytest.raises(FileNotFoundError):
        server.run_tests(*run, resume=True)
    with pytest.raises(InterruptedError):
        server.run_tests(*run, resume=False)
    with pytest.raises(FileExistsError):
        server.run_tests(*run, resume=False)
    with pytest.raises(ValueError, match="未完成"):
        audit.audit_tests(*args)
    server.run_tests(*run, resume=True)
    server.run_tests(*run, resume=True)
    assert calls == list(tests)
    if inside:
        assert (tmp_path / "evaluation" / jobs[1].key / "started").is_file()
        with pytest.raises(ValueError, match=jobs[1].key):
            audit.audit_tests(*args)
    else:
        assert len(audit.audit_tests(*args)[1]) == 3
    (tmp_path / "verified.json").touch()
    with pytest.raises(FileExistsError, match="复核"):
        server.run_tests(*run, resume=True)
