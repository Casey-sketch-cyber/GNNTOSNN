"""检查 04g 汇总在两项封存前拒绝读取分数，旧档复测进入同一敏感性保护。"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest


def test_exact_integer_window(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from report_gin_transfer import reached

    h = [dict(train_score=n/450, val_score=60.) for n in (31499, 31501, 31502, 31498, 31499, 31500)]
    assert reached(h, 70) == dict(epoch=6, val=60.)
    assert reached(h, 72) is None


def test_reports(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_gin_transfer as r
    from gin_mech_probe import packed_bits

    monkeypatch.setattr(r, "read", lambda path: pytest.fail("封存前读了原件"))
    for folder in (None, "seal.json"):
        if folder is not None:
            (tmp_path/folder).write_text("{}")
        with pytest.raises(ValueError, match="分别封存"):
            r.combined(tmp_path, tmp_path / "old")

    def hits(n):
        return dict(correct=n, bits=packed_bits(np.arange(5000) < n))

    def fake(c):
        k = c.variant
        site_names = [*r.sites(), "head.1"] + [f"blocks.{i}.conv.gate" for i in range(1, 5)]
        feature = dict(n=16, rms=.3, silent=10, saturated=1 if c.steps else None,
                       histogram=[10, 5, 0, 0, 0, 0, 0, 0, 1] if c.steps else None)
        layers = {name+(".activation" if not c.old and name in r.sites() else ""): feature
                  for name in site_names}
        acts = dict(layers=layers, blocks={"4": {"output": .8}})
        score = dict(a=3521+int(c.seed<803), s=3376+int(c.seed<804), anorm=3525, snorm=3620)[k]
        recheck = k == "s" and c.seed == 803
        v = dict(**hits(score-int(recheck)), confidence=.5, logit_rms=.2, ce=1.1)
        train = 30500 if k == "s" else 33750
        record = dict(activities=acts, train=dict(ce=.7, correct=train), val=v, start_ns=500,
                      end_ns=700, card=0, replay=dict(passes=[hits(score)]*10) if recheck else None)
        history = [dict(train_score=train/450, train_loss=.8, val_score=score/50)]*200
        return c, dict(history=history, val_score=score/50, epochs=200, windows=[[0, 100, 450]],
                       elapsed_seconds=0.00000035, selected_epoch=1), record

    supplied = {side.key: fake(side) for c in r.jobs().values() for side in (c, c.anchor)}
    monkeypatch.setattr(r, "combined", lambda *args: supplied)
    calc = r.calculate
    monkeypatch.setattr(r, "calculate", lambda *args: calc(*args, draws=350))
    args = ["report", "--root", str(tmp_path)]
    monkeypatch.setattr(sys, "argv", args)
    r.main()
    with pytest.raises(FileExistsError):
        r.main()
    result = json.loads((tmp_path / "summary.json").read_text(encoding="utf8"))
    md = (tmp_path / "summary.md").read_text(encoding="utf8")
    leads = r.describe_leads([{}, {}, dict(delta=.7, verdict="unclear"), dict(delta=-1., verdict="behind")])
    assert "仅均值领先" in leads and "落后" in leads
    assert result["goal"] == "both" and len(result["observations"]) == 20
    assert result["tests"][0]["delta"] == pytest.approx(72.4-67.532)
    assert result["tests"][0]["first_probe_delta"] == pytest.approx(72.4-67.532+.004)
    assert result["tests"][0]["sensitivity"]["envelope"]["range"][1] == pytest.approx(72.4-67.532+.004)
    assert result["observations"]["plus-s-s803-T8"]["disputed"] == 1
    assert "未达到" in md and "plus-s-07-s803-T8.json" in md and "plus-s-s803-T8.json" in md
    assert "脉冲自身增益下限" in md
    for protection in ("envelope", "uniform"):
        floor = result["tests"][1]["sensitivity"][protection]["gain"]
        assert floor == pytest.approx(result["tests"][0]["sensitivity"][protection]["range"][0])
        assert f"| {floor:+.3f} |" in md
    assert md.count("](") >= 44
    assert set(result["activity"]["anorm"]) == set(r.LOCATIONS)
    assert result["activity"]["snorm"]["later"]["n"] == 5*4*16
    assert result["totals"]["active_hours"]["0"] == pytest.approx(550/3.6e12)
    for block in md.split("\n\n"):
        widths = {line.count("|") for line in block.splitlines() if line.startswith("|")}
        assert len(widths) <= 1
    monkeypatch.setattr(sys, "argv", [*args, "--check"])
    r.main()
    (tmp_path / "summary.json").write_text("{}")
    with pytest.raises(ValueError, match="复算不一致"):
        r.main()


def test_only_unaffected_anchors_enter_comparison(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_gin_transfer as r
    from gin_mechanism import cases
    from gin_transfer import reference

    old, new = tmp_path / "old", tmp_path / "new"
    old.mkdir()
    new.mkdir()
    queue = r.jobs()
    registry = dict(commit=r.RUN, matrix={k: {"anchor": r.content_hash(reference(j))}
                                          for k, j in queue.items()})
    monkeypatch.setattr(r, "MATRIX", r.content_hash(registry["matrix"]))
    previous = dict(commit=r.OLD_RUN, budget={}, card=0)
    old_rows = {c.key: (c, {}, {}) for c in cases() if c.old}
    for job in queue.values():
        old_rows[job.anchor.key] = (job.anchor, reference(job), {})
    files = {key: dict(status="verified") for key in old_rows}
    seal = dict(quarantine={r.FAILED: {}}, files=files)
    for path, data in ((old/"registration.json", previous), (new/"registration.json", registry),
                       (old/"seal.json", seal), (new/"seal.json", {})):
        path.write_text(json.dumps(data), encoding="utf8")
    monkeypatch.setattr(r.prior, "metadata", lambda *a: previous)
    monkeypatch.setattr(r.prior, "verify_anchors", lambda *a: None)
    monkeypatch.setattr(r, "inventory", lambda *a: ({}, queue))

    def checked(path, meta, head):
        assert path == old and meta == previous and head == r.ARCHIVE
        return old_rows

    monkeypatch.setattr(r.quarantine, "checked", checked)
    assert len(r.combined(new, old)) == 20
    fake = json.loads(json.dumps(registry))
    fake["matrix"][next(iter(queue))]["init"] = "0"*64
    (new/"registration.json").write_text(json.dumps(fake))
    with pytest.raises(ValueError, match="初值矩阵"):
        r.combined(new, old)
    (new/"registration.json").write_text(json.dumps(registry))
    for key in (next(iter(queue.values())).anchor.key, "gin-a-s805-T0"):
        files[key]["status"] = "quarantined"
        (old/"seal.json").write_text(json.dumps(seal))
        with pytest.raises(ValueError, match="原锚点"):
            r.combined(new, old)
        files[key]["status"] = "verified"
    seal["quarantine"] = {}
    (old/"seal.json").write_text(json.dumps(seal))
    with pytest.raises(ValueError, match="原锚点"):
        r.combined(new, old)
