"""04o 只在合成目录测试白名单、匿名摘要、逐份链接与归档后复算。"""
from copy import deepcopy
import json
import os
import re
import sys
import tarfile

import pytest
from conftest import ROOT
from test_readout_receipts import save
from test_readout_held import fake_evaluation

sys.path.insert(0, str(ROOT/"scripts"))

import readout_results as analysis
import report_readout as report
import ship_readout as ship
from direct_export import read
from gin_noise_sources import lf
from readout_recount import recount


def fake_record(root, result, pressure):
    return dict(task="04o", plan=result["plan"], train=result["train"], probe=result["probe"],
                commit=result["commit"], anchors=report.anchors(root),
                decisions={k: report.TEAMS for k in report.PHASES[2:]},
                checks=dict(mode_before="000", mode_after="000", screen=72, confirm=result["models"],
                            probes=read(root/"probes/frozen.json")["count"],
                            train_pressure=pressure["train"]["manifest_sha256"],
                            probe_pressure=pressure["probe"]["manifest_sha256"],
                            training_flags=lf(ROOT/"tasks/04o-training-flags.md")))


def syntax(doc, root):
    width = 0
    for line in doc.splitlines():
        if line.startswith("|"):
            width = width or line.count("|")
            assert line.count("|") == width and line.endswith("|")
        else:
            width = 0
        for part in re.findall(r"\]\((records/[^)]+)\)", line):
            assert (root/part).is_file()


@pytest.mark.parametrize("same", (True, False))
def test_full_export(tmp_path, monkeypatch, same):
    base = tmp_path/"source"
    base.mkdir()
    fit, probes, out, jobs = fake_evaluation(base, monkeypatch, same=same)
    monkeypatch.setattr(analysis, "TRAIN", "a"*40)
    result = analysis.compute(base, draws=131)
    checked = recount(base, result, draws=131)
    docs = report.output(result, checked)
    folder = tmp_path/"archive"
    folder.mkdir()
    inventory = ship.manifest(base)
    assert all(key.endswith(".json") for key in inventory)
    assert "fit/release.json" in inventory and "evaluation/capture.json" in inventory
    pressure = {k: dict(frozen=lf(base/d/"frozen.json"), manifest_sha256="d"*64)
                for k, d in (("train", "fit"), ("probe", "probes"))}
    pressure["capture"] = ship.card_samples([read(p) for p in (out/"pressure").glob("*.json")])
    approval = fake_record(base, result, pressure)
    report.validate_release(base, result, approval, pressure)
    bad = deepcopy(approval)
    bad["decisions"]["joint"] = report.TEAMS[:2]
    with pytest.raises(ValueError):
        report.validate_release(base, result, bad, pressure)
    evidence = tmp_path/"evidence.json"
    save(evidence, approval)
    for k in ("logs", "checks"):
        (base/k).mkdir()
    for k in report.PHASES:
        (base/"checks"/(k+".exit")).write_text("0\n", encoding="utf8")
        (base/"logs"/(k+".log")).write_text(k+"\n", encoding="utf8")
    receipt = ship.metadata(base, result, pressure, docs, inventory, "e"*40, approval=evidence)
    docs.update({"receipt.json": report.as_json(receipt), "pressure.json": report.as_json(pressure)})
    dest = tmp_path/"test.tar.gz"
    bad = dict(docs)
    bad["runs.md"] += " /home/example "
    with pytest.raises(ValueError, match="路径"):
        ship.pack(base, dest, inventory, bad)
    assert not dest.exists()
    assert ship.pack(base, dest, inventory, docs) == len(inventory)+8
    with tarfile.open(dest, "r:gz") as package:
        assert all(m.isreg() and m.name.endswith((".json", ".md")) for m in package)
        package.extractall(folder, filter="data")
    for name, body in docs.items():
        if name.endswith(".md"):
            syntax(body, folder)
    assert docs["runs.md"].count("[重载]") == len(jobs)
    assert docs["screen.md"].count("|是|") == 5
    assert "第二至第四层" in docs["probes.md"]
    monkeypatch.setattr(analysis, "REPORT", folder)
    monkeypatch.setattr(report, "REPORT", folder)
    monkeypatch.setattr(report, "APPROVAL", evidence)
    calc = analysis.compute
    monkeypatch.setattr(analysis, "compute", lambda path: calc(path, draws=131))
    monkeypatch.setattr(report, "recount", lambda *args: recount(*args, draws=131))
    assert report.check() == checked
    (folder/"tables.md").write_text("altered\n", encoding="utf8")
    with pytest.raises(ValueError, match="表格"):
        report.check()
    with pytest.raises(FileExistsError):
        ship.pack(base, dest, inventory, docs)


def test_probe_pressure(tmp_path):
    save(tmp_path/"registration.json", {"jobs": ["x", "y"]})
    save(tmp_path/"frozen.json", {})
    for i, name in enumerate(("x", "y")):
        save(tmp_path/"reports"/(name+".json"),
             dict(start_ns=2, done_ns=20, card=i, refit={"one": {}} if i else {}))
        for j in range(3+2*i):
            sample = dict(free=30000, loads=0, sm=0., ns=5+j, ratio=None)
            if i:
                sample.update(loads=4096, sm=24.)
            save(tmp_path/"pressure"/f"{name}-{j}.json",
                 dict(key=name, card=i, reason=None, checks=[sample]))
    p = ship.probe_pressure(tmp_path)
    assert p["events"] == 8 and p["cards"][1]["external_samples"] == 5
    path = tmp_path/"pressure/y-1.json"
    row = read(path)
    row["checks"][0]["sm"] = 26.
    path.write_text(json.dumps(row), encoding="utf8")
    with pytest.raises(ValueError, match="压力超限"):
        ship.probe_pressure(tmp_path)


def synthetic_pressure(root):
    sample = dict(ratio=None, sm=0., loads=0, free=50123)
    fit, probes = root/"fit", root/"probes"
    for step in ("screen", "confirm"):
        reg = read(fit/(step+".json"))
        for name in reg["jobs"]:
            t = read(fit/"training"/(name+".json"))
            for number, (stage, epoch) in enumerate((("start", 0), ("reload", 2), ("end", 2))):
                stamp = t["windows"][0][1]+number
                save(fit/"pressure"/f"{name}-{stage}-{epoch}.json",
                     dict(card=t["card"], key=name, stage=stage, epoch=epoch, reason=None,
                          begin_ns=stamp, end_ns=stamp, checks=[dict(sample, ns=stamp)]))
    for name in read(probes/"registration.json")["jobs"]:
        q = read(probes/"reports"/(name+".json"))
        for i in range(3+2*len(q.get("refit", {}))):
            save(probes/"pressure"/f"{name}-{i}.json",
                 dict(card=q["card"], key=name, reason=None,
                      checks=[dict(sample, ns=q["start_ns"]+1+i)]))
    return {"train": ship.summarize(fit, "a"*40), "probe": ship.probe_pressure(probes)}


def test_export_command_after_release(tmp_path, monkeypatch):
    base = tmp_path/ship.NEW
    base.mkdir(mode=0o700)
    fit, probes, out, _ = fake_evaluation(base, monkeypatch)
    monkeypatch.setattr(analysis, "TRAIN", "a"*40)
    for folder in (fit, probes, out, base/"data"):
        folder.chmod(0o700)
    mock_w = base/"data/W.pt"
    assert (fit/"release.json").is_file() and mock_w.stat().st_size == 0
    pressure = synthetic_pressure(base)
    approval = tmp_path/"review.json"
    payload = fake_record(base, analysis.compute(base, draws=3), pressure)
    save(approval, payload)
    for sub, fmt, value in (("logs", "log", "ok"), ("checks", "exit", "0")):
        (base/sub).mkdir()
        for name in report.PHASES:
            (base/sub/f"{name}.{fmt}").write_text(value+"\n", encoding="utf8")
    monkeypatch.setattr(ship, "APPROVAL", approval)
    monkeypatch.setattr(ship.guard, "personal_dir", lambda: tmp_path)
    monkeypatch.setattr(ship.guard, "check_sources", lambda: None)
    monkeypatch.setattr(ship, "check_sources", lambda record: "f"*40)
    monkeypatch.setattr(ship, "compute", lambda path: analysis.compute(path, draws=129))
    monkeypatch.setattr(ship, "recount", lambda *args: recount(*args, draws=129))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    previous = os.umask(0o077)
    try:
        mock_w.chmod(0o400)
        with pytest.raises(ValueError, match="权限"):
            ship.main()
        assert not list(base.glob("*.tar.gz"))
        mock_w.chmod(0)
        ship.main()
    finally:
        os.umask(previous)
    archive, = base.glob("*.tar.gz")
    assert archive.name == "approved-"+lf(out/"seal.json")[:16]+".tar.gz"
    assert mock_w.stat().st_mode & 0o777 == 0
    with tarfile.open(archive, "r:gz") as tar:
        receipt = json.load(tar.extractfile("receipt.json"))
        assert receipt["approval_sha256"] == lf(approval)
        assert "records/fit/release.json" in tar.getnames()
        assert all(m.name.endswith((".md", ".json")) and m.isreg() for m in tar)
        assert len(tar.getnames()) == receipt["records"]+8
