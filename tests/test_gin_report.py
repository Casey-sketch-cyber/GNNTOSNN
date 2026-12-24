"""将人造的所有候选和确认记录送入正式汇总，检查去重和配方选择。"""
import json
from pathlib import Path

import numpy as np
import pytest


def test_public_summary_with_complete_fake_runs(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import gin_estimates as stats
    import gin_study as s
    from gin_fair import schedule, selection
    import report_gin_verify as report
    fake = lambda job: 80 if job.index == 0 else 51
    selected = selection(fake)
    groups, expected, answers = {}, {}, {}
    for arm in s.ARMS:
        groups[arm] = {}
        for phase in ("screen", "final"):
            for j in schedule(arm, phase, fake):
                expected[j.key] = j
        for label, group in s.panel(arm, selected, True).items():
            groups[arm][label] = [j.key for j in group]
            for j in group:
                expected[j.key] = j
                n = 6000 if j.arm.endswith("-a") else 6500
                answers[j.key] = np.arange(10000) < n
    rows = {}
    for j in expected.values():
        rows[j.key] = dict(stage=j.stage, job=vars(j), params=vars(j.params), peak_bytes=2**25,
                           selected_epoch=20, epochs=40, val_score=fake(j), elapsed_seconds=40.,
                           history=[dict(epoch=1, lr=.001, train_score=30.),
                                    dict(epoch=2, lr=.0005, train_score=67.)],
                           windows=[[0, 1, int(40e9)+1]])
    clock = {arm: 1. for arm in s.ARMS}
    manifest = dict(groups=groups, selected=selected, parameters={"gin": 1, "plus": 2})
    original = stats.cross
    monkeypatch.setattr(stats, "cross", lambda a,b,seed: original(a,b,seed,draws=100))
    output = report.compute(manifest, answers, rows, clock)
    assert output["comparisons"]["gin"]["verdict"] == "snn"
    assert output["arms"]["gin-s"]["T4"]["mean_nominal_train_hours"] is None
    assert output["arms"]["plus-s"]["T16"]["mean_nominal_train_hours"] is None
    assert output["arms"]["plus-s"]["best"]["mean_nominal_train_hours"] == pytest.approx(40/3600)
    assert output["comparisons"]["plus"]["delta_pp"] == 5.
    assert output["comparisons"]["plus"]["gains"]["ann"]["mean"] == 0
    assert output["costs"]["all"]["all"]["n"] == len(expected)
    assert output["costs"]["all"]["all"]["union_gpu_h"] == pytest.approx(40/3600)
    assert len(answers) == 6*3+5*2+8
    output["extension"] = dict(t4=report.group([1., 2.]), t8=report.group([2., 3.]),
                               ann=report.group([3., 4.]), vs_t4=1., vs_ann=-1.,
                               review=False, detail=[])
    json.dumps(output, allow_nan=False)
    text = report.summary(output, rows)
    assert text.count("第 2 轮、67.00%") == 6
    assert "脉冲版可靠领先" in text
    assert "原配方逐次分数" in text and "调优后逐次分数" in text
    assert "主比较峰值 MiB | 全部峰值 MiB" in text
    assert "标准档四步相对相同编号的普通版为 +5.000 点" in text
    assert report.detail(output, rows, answers).count("/report.json") == len(answers)
