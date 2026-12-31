"""04n 报告与导出白名单。测试只在临时目录构造虚拟记录。"""
import json
import sys
import tarfile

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
