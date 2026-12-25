"""在合成记录上检查前向摘要和数值证据绑定。"""
import hashlib
import json
from pathlib import Path

import pytest


def test_forward_report(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import report_gin_forward as report
    from gin_mechanism import cases
    from gin_study import content_hash

    def write(name, data):
        path = tmp_path / (name + ".json")
        path.write_text(json.dumps(data), encoding="utf8")
        return report.sha256(path)

    def comparison(n):
        block = dict(order=list(map(str, range(n))), first=None)
        block["layers"] = {k: dict(n=32, unequal=0, max_abs=0., boundary=None)
                           for k in block["order"]}
        return block

    data = report.read(report.EVIDENCE)
    manifest = dict(commit=report.RUN)
    seal = dict(registration=content_hash(manifest), files={}, archive_commit=report.AUDIT,
                status="sealed_with_quarantine", quarantine={report.FAILED: {}})
    proof = dict(plan=hashlib.sha256(report.PLAN.read_bytes().replace(b"\r\n", b"\n")).hexdigest(),
                 plan_commit=report.LOCK, training_commit=report.RUN, commit=report.AUDIT,
                 threads=1, graphs=512, versions=data["versions"], weights={}, records={},
                 training_input=next(r["file"] for r in data["splits"] if r["split"] == "train"),
                 anchors=write("anchors", {}), registration=write("registration", manifest))
    (tmp_path / "training").mkdir()
    for c in cases():
        if c.variant not in ("grid", "rate"):
            continue
        key = c.key
        row = dict(weights_sha256=hashlib.sha256(key.encode()).hexdigest())
        proof["weights"][key] = row["weights_sha256"]
        write("training/" + key, row)
        seal["files"][key] = dict(training=content_hash(row), status="verified")
        n, bs = (8, 128) if c.family == "gin" else (21, 16)
        check = dict(graphs=512, same=comparison(n), cascade=comparison(n),
                     varying_input_batches={str(i): [False]*(512//bs) for i in range(n)},
                     max_abs=0., rms=0., different_predictions=0)
        proof["records"][key] = dict(batch_size=bs, theta=c.params.threshold,
                                     fp32=check, fp64=None)
    row = proof["records"]["gin-grid-s801-T0"]
    row["fp64"] = dict(row["fp32"])
    row["fp32"]["max_abs"] = 1e-12
    proof["seal"] = write("seal", seal)
    result = report.markdown(tmp_path, proof)
    assert result.count("| FP32 |") == 22 and result.count("| FP64 |") == 1
    seal["files"]["gin-grid-s801-T0"]["status"] = "quarantined"
    proof["seal"] = write("seal", seal)
    with pytest.raises(ValueError, match="权重"):
        report.markdown(tmp_path, proof)
    seal["files"]["gin-grid-s801-T0"]["status"] = "verified"
    proof["seal"] = write("seal", seal)
    row["fp64"] = None
    with pytest.raises(ValueError, match="双精度"):
        report.markdown(tmp_path, proof)
    write("seal", {})
    with pytest.raises((ValueError, KeyError)):
        report.markdown(tmp_path, proof)
