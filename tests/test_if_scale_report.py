"""04n 报告与导出白名单。测试只在临时目录构造虚拟记录。"""
import json
import os
import sys
import tarfile
from unittest.mock import Mock

import pytest
from conftest import ROOT
from test_if_scale_receipts import make_simulation

sys.path.insert(0, str(ROOT/"scripts"))

import if_scale_stats as stats
import report_if_scale as report
import ship_if_scale as ship


def test_tables_and_minimal_export(tmp_path):
    folder = tmp_path/"fit"
    commit = make_simulation(folder, True)
    result = stats.compute(folder, commit, 141)
    status = report.verify(folder, result, 141)
    products = report.output(result, status)
    assert len(json.loads(products["summary.json"])["groups"]) == 15
    assert products["tables.md"].count("仅描述") == 46
    assert products["tables.md"].count("46032") == 1
    assert products["tables.md"].count("未开启") >= 6
    assert "gin-B − gin-A − gcn-B + gcn-A" in products["tables.md"]
    assert "gcn-G − gcn-P" in products["tables.md"]
    assert products["runs.md"].count("](records/training/") == 120
    assert products["runs.md"].count("](records/holdout/") == 120
    assert products["runs.md"].count("](records/reload/") == 240
    other = folder/"models"
    other.mkdir()
    (other/"last.pt").write_bytes(b"EXCLUDE")
    (folder/"other.json").write_text("{}", encoding="utf8")
    products.update({"pressure.json": "{}", "receipt.json": "{}"})
    dest = tmp_path/"approved.tar.gz"
    assert ship.pack(folder, dest, products, True) == 493
    with tarfile.open(dest) as source:
        assert len(source.getmembers()) == 493
        assert all(obj.isfile() and obj.mode == 0o600 and not obj.uname and not obj.gname
                   and not obj.name.startswith("/") and ".." not in obj.name for obj in source)
        assert not any("last.pt" in f or "other.json" in f for f in source.getnames())
        assert source.extractfile("tables.md").read().decode("utf8") == products["tables.md"]
    with pytest.raises(FileExistsError):
        ship.pack(folder, dest, products, True)
    with pytest.raises(ValueError, match="导出集合"):
        ship.pack(folder, dest, products, False)


@pytest.mark.parametrize("bad", [{"command": 1}, {"x": [{"user": 2}]}, {"x": "/home/example"}])
def test_sensitive_record(tmp_path, bad):
    path = tmp_path/"record.json"
    path.write_text(json.dumps(bad), encoding="utf8")
    with pytest.raises(ValueError):
        ship.checked_record(path)


@pytest.mark.parametrize("case", ["partial", "paused", "fail", "exit", "missing", "review", "head"])
def test_no_early_statistics(tmp_path, monkeypatch, case):
    root = tmp_path/ship.NEW/"fit"
    work = tmp_path/(ship.NEW+"-work")/"checks"
    root.mkdir(parents=True)
    work.mkdir(parents=True)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(ship.guard, "check_sources", lambda: None)
    monkeypatch.setattr(ship.guard, "personal_dir", lambda: tmp_path)
    monkeypatch.setattr(ship, "RELEASE", tmp_path/"approval.json")
    monkeypatch.setattr(ship, "summarize", lambda *a: {"manifest_sha256": "e"*64})
    check = Mock(side_effect=AssertionError("不应提前进入统计"))
    monkeypatch.setattr(ship, "compute", check)
    for phase in ("profile", "train", "holdout"):
        (work/(phase+".exit")).write_text("75" if phase == "train" and case == "exit" else "0")
    if case != "partial":
        (root/"seal.json").touch()
    if case in ("paused", "fail"):
        (root/("pause1" if case == "paused" else "failed")).touch()
    (root/"frozen.json").write_text('{"count":120}', encoding="utf8")
    (root/"registration.json").write_text("{}", encoding="utf8")
    approval = dict(commit=ship.read(ship.APPROVAL)["commit"], frozen=ship.lf(root/"frozen.json"),
                    registration=ship.lf(root/"registration.json"), pressure_manifest="e"*64,
                    count=120, train_exit=0, mode_before_release="000", analysis_commit="1"*40,
                    approved=["Codex", "Claude Opus 5.6", "Gemini 4 Neon"])
    if case == "review":
        approval["approved"].pop()
    if case != "missing":
        ship.RELEASE.write_text(json.dumps(approval), encoding="utf8")
    revision = Mock(side_effect=ValueError("版本异常"))
    monkeypatch.setattr(ship, "source_revision", revision)
    mask = os.umask(0o077)
    try:
        with pytest.raises((ValueError, FileNotFoundError)):
            ship.main()
    finally:
        os.umask(mask)
    assert revision.call_count == int(case == "head")
    check.assert_not_called()


def test_analysis_revision():
    head = ship.subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    assert ship.source_revision(head) == head
    with pytest.raises(ship.subprocess.CalledProcessError):
        ship.source_revision(ship.read(ship.APPROVAL)["plan_commit"])
