"""构造手工匿名账本，不打开任何数据集。独立复算与主程序不得共享计分代码。"""
import ast
import hashlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from countgin import metrics, recheck, report
from countgin.base import DATA, FOLDS, canonical, digest, load_json, record
from countgin.spec import ALL, CONFIRM, NETS, SCREEN


def fixture(folder, monkeypatch):
    path = folder/"results"
    path.mkdir()
    (folder/"tasks").mkdir()
    monkeypatch.setattr(report, "ROOT", folder)
    monkeypatch.setattr(report, "code_version", lambda: "demo")
    monkeypatch.setattr(report, "check_revision", lambda *_: None)
    ref = {}
    counts, trials, blocks, pieces = {}, {}, {}, {}
    rng = np.random.default_rng(5361)
    for key, (label, n, k, _, _) in DATA.items():
        sizes = np.full(10, n//10)
        sizes[:n % 10] += 1
        full = [[int(a) for a in np.bincount(np.arange(s) % k)] for s in sizes]
        total = np.sum(full, axis=0)
        counts[key], trials[key] = [], []
        for i, size in enumerate(sizes.tolist()):
            pred = {}
            y = np.arange(size) % k
            g = np.arange(size)
            g[0] = 1
            valid = full[(i+1) % 10]
            tally = total-full[i]-valid
            for index, method in enumerate(ALL):
                grid = [(SCREEN, c) for c in range(4)]
                config = (i+index) % 4
                if method in NETS:
                    grid += [(seed, config) for seed in CONFIRM]
                for seed, cfg in grid:
                    row = {"method": method, "seed": seed, "config": cfg, "fold": i,
                           "final": seed in CONFIRM if method in NETS else cfg == config,
                           "chosen": 20, "stopped": 50, "train_correct": int(tally.sum())-101,
                           "majority": int(tally.max()), "nt": int(tally.sum()), "nv": sum(valid),
                           "v_correct": 110-int(config != cfg), "v_loss": .4, "seconds": .814,
                           "trial": "0"*64, "reload": "1"*64, "hash": "2"*64}
                    if method in NETS:
                        row.update(train_loss=.31, old=[1, 16], old_v=[102, .7],
                                   parameters=200+index, order="3"*64, weights="4"*64, initial="5"*64)
                        if method == "sage" and i < 5:
                            row.update(chosen=189, stopped=200)
                        if method == "mean" or (method == "ginr" and i % 2):
                            row["train_correct"] = row["majority"]
                    elif method in ("ldp", "wl", "oa"):
                        row.update(chosen=1, stopped=1, v_loss=None)
                    else:
                        row.update(stopped=65, terminal=False)
                    trials[key].append(row)
                z = rng.integers(0, k, (3 if method in NETS else 1, size))
                if method in ("gind", "deepsets"):
                    z[:, :120] = y[:120]
                pred[method] = z
            stats = metrics.grouped(y, g, pred, k)
            counts[key].append(stats)
            pieces[f"{key}-{i}.json"] = hashlib.sha256(canonical(stats)+b"\n").hexdigest()
        blocks[key] = {"switch": dict(sufficient=key != "n1", removed=50, unchanged=0,
                                      input_identical=True), "edges": 1000 if key == "n1" else 200,
                       "graphs": n, "name": label, "split": {"classes": total.tolist(),
                       "fold_classes": full, "fold_groups": (sizes-1).tolist(), "groups": n-10}}
    ref["manifest"] = record(path/"manifest.json", {"datasets": blocks})
    monkeypatch.setattr(report, "MANIFEST", ref["manifest"])
    ref["fitted"] = record(path/"fitted.json", {"version": "F", "freeze": "sealed-models",
        "tasks": list(range(120)), "started": 1, "frozen": 2, "H_and_Y_unopened": True,
        "all_candidates_verified": True,
        "totals": {k: dict(net_screen=600, net_final=450, classic=240, models=510) for k in DATA}})
    ref["predicted"] = record(path/"predicted.json", {"version": "P", "finished": 3,
        "frozen_models": "sealed-models", "sealed": "sealed-preds", "H_closed": True,
        "Y_unopened": True, "receipts": list(range(60)), "totals": {k: 510 for k in DATA}})
    ref["counts"] = record(path/"counts.json", counts)
    ref["trials"] = record(path/"trials.json", trials)
    score_sha = record(path/"scored.json", dict(ref, version="demo", started=4, finish=5, closed=True, folds=30,
           opened=[f"{k}/Y{i}.npz" for k in DATA for i in FOLDS], labels_opened_once=True,
           freeze="sealed-models", sealed="sealed-preds", fragments=pieces))
    (path/"score.sha256").write_bytes((score_sha+"\n").encode())
    approval = dict(ref, version="demo-parent", closed=report.CLOSED, fit="F", predict="P", freeze="sealed-models",
                    sealed="sealed-preds")
    for phase in ("predict", "score"):
        record(folder/"tasks"/f"05b-{phase}-approved.json",
               dict(approval, stage=phase, protocol=report.PROTOCOL,
                    approved=["Codex", "Claude Opus 5.6", "Gemini 4 Neon"]))
    return path


def test_reporting_pair(tmp_path, monkeypatch):
    inputs = fixture(tmp_path, monkeypatch)
    target = tmp_path/"report"
    report.main(inputs, target)
    result = recheck.verify(inputs, target)
    assert result["passed"] and set(result["datasets"]) == set(DATA)
    assert result["t975_df9"] == pytest.approx(2.26215716)
    text = (target/"tables.md").read_text()
    assert text.count("### GIN-D 减对手") == 3 and "未定（训练受限）" in text
    assert "未定（换边不足）" in text and "仅展示" in text
    assert all(label in text for label, *_ in DATA.values())
    summary_path = target/"summary.json"
    summary = load_json(summary_path)
    changed = summary["datasets"]["rb"]["paired"]["pna"]["accuracy"]
    changed["lo"] += .0002
    summary_path.write_bytes(canonical(summary))
    with pytest.raises(ValueError, match="/pna/accuracy/lo"):
        recheck.verify(inputs, target)
    (inputs/"counts.json").write_text("{}")
    with pytest.raises(ValueError, match="来源不符"):
        report.verified(inputs)
    with pytest.raises(ValueError, match="文件摘要"):
        recheck.verify(inputs, target)


def test_independent_script():
    tree = ast.parse(Path(recheck.__file__).read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            assert node.level == 0 and node.module in sys.stdlib_module_names
        if isinstance(node, ast.Import):
            assert all(n.name in sys.stdlib_module_names for n in node.names)


@pytest.mark.parametrize("name", ["ledger", "groups", "majority", "model", "old"])
def test_reject_inconsistent_counts(tmp_path, monkeypatch, name):
    p = fixture(tmp_path, monkeypatch)
    data, hashes = report.verified(p)
    assert digest(p/"manifest.json") == hashes["manifest"]
    ds = data["manifest"]["datasets"]["rb"]
    t = data["trials"]["rb"]
    f = data["counts"]["rb"]
    if name == "ledger":
        f[0]["gin"][0]["confusion"][0][0] -= 1
    elif name == "groups":
        f[0]["gin"][0]["by_size"][0][2] += 1
    elif name == "majority":
        t[3]["majority"] -= 1
    elif name == "model":
        t[4]["config"] = 1
    else:
        t[4]["old"] = [1, 8]
    with pytest.raises(ValueError):
        recheck.reproduce("rb", ds, f, t, recheck.quantile_t9())


def test_score_receipt_anchor(tmp_path, monkeypatch):
    p = fixture(tmp_path, monkeypatch)
    bundled = load_json(p/"scored.json")
    bundled["finish"] = 6
    (p/"scored.json").write_bytes(canonical(bundled)+b"\n")
    with pytest.raises(ValueError, match="来源不符"):
        report.verified(p)
    (p/"score.sha256").write_text("bad")
    with pytest.raises(ValueError, match="标准输出"):
        report.verified(p)


def test_report_cannot_change_statistics_after_scoring(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(["git", "-c", "user.name=Fixture", "-c",
                                        "user.email=test@localhost", "-c", "commit.gpgsign=false",
                                        *args], text=True, cwd=tmp_path).strip()

    def commit(name, value):
        p = tmp_path/name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value)
        git("add", ".")
        git("commit", "-m", "synthetic")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    monkeypatch.setattr(report, "ROOT", tmp_path)
    parent = commit("scripts/countgin/metrics.py", "cut=2")
    scored = commit("tasks/05b-score-approved.json", "{}")
    reviewed = commit("results/example", "ok")
    report.check_revision(scored, reviewed, parent)
    with pytest.raises(ValueError, match="父提交"):
        report.check_revision(scored, reviewed, scored)
    changed = commit("scripts/countgin/metrics.py", "cut=1.5")
    with pytest.raises(subprocess.CalledProcessError):
        report.check_revision(scored, changed, parent)


def test_two_reasons():
    assert report.status(dict(limited=True, switch_sufficient=False, status="unresolved")) == \
        "未定（训练受限、换边不足）"
