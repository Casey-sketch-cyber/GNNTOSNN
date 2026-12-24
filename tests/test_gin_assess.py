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
                order_hash="f"*64, correct_bits=np.packbits(hits).tobytes().hex(),
                correct=k, accuracy=k/100)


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
    bits = audit.check_test(row, {})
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
    rows[next(iter(rows))]["init"] = "bad"
    with pytest.raises(ValueError, match="初始"):
        audit.inventory(tmp_path)
    (tmp_path / "training" / "extra.json").touch()
    with pytest.raises(ValueError, match="多余"):
        audit.inventory(tmp_path)
