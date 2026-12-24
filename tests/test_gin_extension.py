"""只查历史记录和模拟目录，不读取图。"""
import os
from pathlib import Path

import pytest


@pytest.fixture
def ext(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import gin_extension
    return gin_extension


def test_exact_matrix(ext):
    case = ext.plan()
    assert case.key.as_posix() == "cifar10-sp/gin_plus/T8"
    assert case.setting == {"steps": 8, "kind": "IF", "threshold": 1., "factor": 1.}
    assert case.seeds == (0, 1)
    assert case.cfg.epochs == 200
    with pytest.raises(ValueError):
        case.raw(2)
    _, refs = ext.teacher(case)
    assert len(refs) == 4
    assert sum(ext.correct(r["test_score"]) for r in refs) == 27385


def test_extension_registration(ext, monkeypatch, tmp_path):
    monkeypatch.setattr(os, "getuid", lambda: tmp_path.stat().st_uid, raising=False)
    base = tmp_path.resolve()
    root = ext.registration(base, "abc", True)
    assert ext.registration(base, "abc") == root
    with pytest.raises(FileExistsError):
        ext.registration(base, "abc", True)
    with pytest.raises(ValueError):
        ext.registration(base, "old")


@pytest.mark.parametrize("proof", [".json", ".json.tmp", ".test-started.tmp", "claim"])
def test_never_repeat(ext, tmp_path, proof):
    work, target = ext.coordinates(tmp_path, ext.plan(), 0)
    assert not ext.resume_allowed(work, target)
    work.mkdir(parents=True)
    with pytest.raises(RuntimeError):
        ext.resume_allowed(work, target)
    (work / "checkpoint.pt").touch()
    assert ext.resume_allowed(work, target)
    target.parent.mkdir(parents=True)
    path = work / "test-claim.json" if proof == "claim" else target.with_suffix(proof)
    path.touch()
    with pytest.raises(FileExistsError):
        ext.resume_allowed(work, target)
