"""04i 封存后端到端复核，不访问图和模型。"""
import json
import sys

from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))
from gin_spatial_sources import REPORT
from report_gin_spatial import compute


def test_spatial_archive(monkeypatch):
    monkeypatch.chdir(ROOT)
    saved = json.loads((REPORT/"summary.json").read_text(encoding="utf-8"))
    result = compute()
    assert result == saved
    assert result["models"] == 61 and result["edges"] == 481864
    assert len(result["primary"]) == 7 and len(result["extra"]) == 2
    assert result["status"] == "否决统一预测"
    assert [(p["left"], p["right"]) for p in result["primary"] if p["reverse"]] == [("s", "grid")]
    assert [(p["left"], p["right"]) for p in result["primary"] if p["passes"]] == [("snorm", "s")]
