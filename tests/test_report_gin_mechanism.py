"""04f 汇总表只用合成记录覆盖所有分支，不读取真实评测。"""
import json
from pathlib import Path

import numpy as np


def test_full_summary_layout(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import gin_mechanism as study
    import report_gin_mechanism as report
    fake, groups = {}, {f: {} for f in report.FAMILY}
    for c in study.cases():
        bit = dict(correct=2500, ce=1., confidence=.5, logit_rms=2.)
        rec = dict(train=dict(bit, correct=27000), val=bit,
                   activities=dict(layers={"head": dict(n=10, silent=4, rms=.2,
                                                        histogram=[4, 1, 5, 0, 0, 0, 0, 0, 0],
                                                        saturated=0)},
                                   blocks={str(c.config().layers - 1): {"output": 1.}}))
        history = [dict(train_loss=1., train_score=60., val_score=50.) for _ in range(10)]
        row = dict(val_score=50., history=history, selected_epoch=1, epochs=10, key=c.key)
        fake[c.key] = (c, row, rec)
    for c, r, d in fake.values():
        if c.variant not in groups[c.family]:
            matches = [z for z in fake.values()
                       if z[0].variant == c.variant and z[0].family == c.family]
            groups[c.family][c.variant] = report.summarize(matches)
    table = report.activity_table(fake)
    assert table["gin"]["a"]["head"]["n"] == 60
    assert table["plus"]["s"]["head"]["silent"] == 40
    bits = {k: np.zeros((6, 5000), np.uint8) for k in ("a", "s", "ad10", "sd10")}
    bits["ad10"][:, :300] = 1
    checks = [report.evaluate(1, bits, {k: [30000]*6 for k in bits}, draws=128)]
    summary = dict(totals=dict(anchors=22, new=170, epochs=1000),
                   optimizer=report.optimizer_interaction(groups, fake),
                   tests=checks, rechecks={"example": dict(delta=-1, replay=[0]*10, disputed=1)},
                   groups=groups, activities=table, excluded=[], secondary=report.secondary(groups, fake))
    json.dumps(summary, allow_nan=False)
    md = report.markdown(summary)
    assert "每次 ±1 张" in md and "replays/example.json" in md and "支持大幅追回" in md
    assert all(c.variant in md for c in study.cases())
    assert report.runs(fake).count("](probes/") == 192


def test_pipeline_first_bits_and_recompute(monkeypatch, tmp_path):
    """隔离文件封存层，贯通首测、原整数、包络、摘要渲染和 CLI 校验。"""
    import sys

    import pytest
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from gin_mech_budget import estimate
    from gin_mech_probe import packed_bits
    from gin_mech_repeat import FIRST
    from gin_mechanism import cases
    import report_gin_mechanism as r

    meta = r.metadata(r.RUN, estimate({"astrong": 1., "sstrong": 2.}), 0)
    seal = dict(kind="all", quarantine={r.FAILED: {}})
    for filename, data in (("registration", meta), ("seal", dict(seal, archive_commit=r.ARCHIVE)),
                           ("anchors", {"kind": "old"})):
        (tmp_path / f"{filename}.json").write_text(json.dumps(data), encoding="utf8")
    fake = {}
    for c in cases():
        count = 2900 if c.family == "gin" else 3500
        if c.variant == "s":
            count += 194 if c.family == "gin" else -145 + int(c.seed == 805)
        raw = count - int(c.key in (FIRST, r.FAILED))
        evidence = dict(correct=raw, bits=packed_bits(np.arange(5000) < raw),
                        ce=1., confidence=.7, logit_rms=3.)
        extra = None
        if c.key == FIRST:
            extra = {"passes": [dict(correct=count, bits=packed_bits(np.arange(5000)<count))]*10}
        if c.key == r.FAILED:
            extra = {"passes": [dict(correct=raw, bits=evidence["bits"])]*10}
        record = dict(train=dict(evidence, correct=32000), val=evidence, replay=extra, end_ns=200,
                      activities=dict(layers={"head": dict(n=8, silent=2, rms=.2,
                                                           histogram=None, saturated=None)},
                                      blocks={str(c.config().layers-1): {"output": 1.2}}))
        row = dict(history=[dict(train_loss=1., val_score=count/50, train_score=66.)]*12,
                   selected_epoch=1, val_score=count/50, epochs=12, elapsed_seconds=12.,
                   windows=[[0, 100, 150]], key=c.key)
        fake[c.key] = c, row, record
    monkeypatch.setattr(r, "inventory", lambda root, meta, old_only=False:
                        ({"kind": "old"} if old_only else seal, fake))
    evaluate = r.evaluate
    monkeypatch.setattr(r, "evaluate", lambda *a, **kw: evaluate(*a, **kw, draws=128))
    argv = ["report", "--root", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", argv)
    r.main()
    report = r.read(tmp_path / "summary.json")
    assert report["rechecks"][FIRST]["disputed"] == 1
    assert report["rechecks"][FIRST]["delta"] == -1
    assert r.FAILED not in report["rechecks"]
    assert report["quarantine"][r.FAILED] == dict(delta=-1, replay=[-1]*10, disputed=0)
    post = report["tests"][2]
    assert post["verdict"] == "quarantined" and post["cut"] == 1.94
    assert not {"delta", "sensitivity", "welch", "paired", "crossed"} & post.keys()
    assert report["groups"]["gin"]["spost"]["n"] == 6
    for name in ("groups", "activities"):
        affected = report[name]["gin"]["spost"]
        assert affected["status"] == "quarantined" and affected["failed"] == [r.FAILED]
        assert "failed" not in report[name]["gin"]["s"]
    assert "替代第 3 项检验" in (tmp_path/"summary.md").read_text(encoding="utf8")
    other = [r for r in report["secondary"]["gin"] if r["left"] == "spost"]
    assert len(other) == 1 and "delta" not in other[0] and other[0]["verdict"] == "quarantined"
    assert (tmp_path/"summary.md").read_text(encoding="utf8").count("核验未通过，无法判定") == 2
    assert "spost（核验未通过） | 801" in (tmp_path/"runs.md").read_text(encoding="utf8")
    assert [t["seed"] for t in report["tests"] if "seed" in t] == [40401,40402,40404,40405,40406]
    assert report["tests"][4]["delta"] == 3.88
    assert report["tests"][4]["first_probe_delta"] == pytest.approx(3.88-1/300)
    assert report["groups"]["gin"]["s"]["val"] == 61.88
    assert report["optimizer"]["difference"] == pytest.approx(3.88)
    assert all(result["initial_verdict"] in r.VERDICT for result in report["tests"])
    assert {"ad10", "sd10", "apost", "spost"} <= {z["left"] for z in report["secondary"]["gin"]}
    assert {"anodrop", "snodrop"} <= {z["left"] for z in report["secondary"]["plus"]}
    assert "首测效应" in (tmp_path/"summary.md").read_text(encoding="utf8")
    monkeypatch.setattr(sys, "argv", argv+["--check"])
    r.main()
    (tmp_path/"runs.md").write_text("tampered", encoding="utf8")
    with pytest.raises(ValueError, match="复算不一致"):
        r.main()
