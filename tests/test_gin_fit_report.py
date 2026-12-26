"""04k 离线报告只在双重封存后生成，用合成记录检查顺序、引用与不可覆盖。"""
import inspect
import re
import sys

import pytest
from test_gin_fit_archive import paired

import report_gin_fit as report
from direct_export import read
from gin_fit_stats import compute


def test_paired_report(tmp_path, monkeypatch):
    a, b = paired(tmp_path, monkeypatch)
    result = compute(b, a, b/"approval.json", a/"approval.json", draws=48)
    monkeypatch.setattr(report, "REPORT", b)
    monkeypatch.setattr(report, "J_REPORT", a)
    monkeypatch.setattr(report, "compute", lambda: result)
    monkeypatch.setattr(sys, "argv", ["report_gin_fit.py"])
    report.main()
    summary = (b/"summary.md").read_text(encoding="utf8")
    assert read(b/"summary.json") == result
    approval = inspect.signature(compute).parameters
    assert approval["reviewed"].default.as_posix() == "tasks/04k-recovery-reviewed.json"
    assert approval["j_reviewed"].default.as_posix() == "tasks/04j-reviewed.json"
    assert "(../../tasks/04k-recovery-reviewed.json)" in summary
    assert "(../gin-dose/records/incident.json)" in summary
    assert "复用的六组都是 GIN，均未中断" in summary
    assert "Gτ20 同时通过了四个普通对照" in summary
    assert "Sτ20 同时通过" not in summary
    assert summary.count("四项全过") == 1
    assert [x.count("\n") for x in report.comparisons(result)] == [4, 10, 13, 7]
    assert report.groups(result).count("\n") == 13
    rows = (b/"runs.md").read_text(encoding="utf8")
    assert rows.count("\n| ") == 98
    files = re.findall(r"\]\(([^)]+\.json)\)", rows)
    assert len(set(files)) == len(files) == 96*3
    assert sum(f.startswith("../gin-dose/") for f in files) == 48*3
    for name in files:
        path = b/name if name.startswith("records/") else a/name.split("/", 2)[2]
        assert path.is_file()
    with pytest.raises(FileExistsError):
        report.main()
    monkeypatch.setattr(sys, "argv", ["report_gin_fit.py", "--check"])
    report.main()
    with (b/"summary.md").open("a", encoding="utf8") as f:
        f.write("changed")
    with pytest.raises(ValueError, match="复算不一致 summary.md"):
        report.main()


def test_no_unplanned_claims():
    gates = {k: dict(second_open=False, all_four=False) for k in report.CANDIDATES}
    assert "均未达到" in report.headline(dict(gates=gates))
    gates["st0"]["second_open"] = True
    headline = report.headline(dict(gates=gates))
    assert "Sτ0" in headline and "均未达到" not in headline and "没有一个候选" in headline
    assert report.flag_text({}) == "无"
    assert report.flag_text({"st0": ["V", "H"]}) == "Sτ0（V/H）"
    assert report.side("右侧领先", ["st20", "a30"]) == "A30 领先"
