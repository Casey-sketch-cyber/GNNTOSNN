"""隔离绝不能变成普通成功。进度核对只依赖字节和日志，不能解析分数。"""
import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest


@pytest.fixture
def gate(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import gin_mech_gate
    return gin_mech_gate


def put(path, text):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_bytes(text.encode())


def test_bound_fingerprints(gate):
    assert len(gate.PRESERVED) == 6 and len(gate.FAILURE_LOGS) == 3
    for proof, doc in ((gate.PRESERVED, gate.INCIDENT), (gate.FAILURE_LOGS, gate.PLAN),
                       (gate.SCRIPTS, gate.PLAN), (gate.EARLY, gate.GRID_PLAN)):
        body = doc.read_text(encoding="utf8")
        assert all(item in body for item in proof.values())
    assert gate.receipt(secondary=False)["passed"] == 145
    assert gate.receipt(secondary=True)["passed"] == 169


def prepare_logs(g, root, monkeypatch):
    for key in g.required(secondary=True):
        for d in ("training", "probes"):
            put(root / d / (key + ".json"), "not json " + key)
    # 这里故意不写有效 JSON，防止盲交接实现开始读分数。
    for name in g.PRESERVED:
        if name in ("best", "last"):
            p = root / "models" / g.FAILED / (name + ".pt")
        else:
            p = root / name / (g.FAILED + ".json")
        put(p, name)
        monkeypatch.setitem(g.PRESERVED, name, g.sha256(p))
    for rel in g.EARLY:
        monkeypatch.setitem(g.EARLY, rel, g.sha256(root / rel))
    log = root / "logs"
    for i in range(4):
        put(log / "g4f_grid0" / f"grid-{i}.status", "0")
    for tag, files in g.lanes().items():
        d = log / tag
        put(d / "exit", str(int(tag == "g4f_main0")))
        put(d / "batch.sh", f"code {tag}")
        monkeypatch.setitem(g.SCRIPTS, tag, g.sha256(d / "batch.sh"))
        done = []
        for file, keys in files.items():
            lines = []
            phase = file.split("-")[0]
            marker = f"done {phase} failures={int(g.FAILED in keys)}"
            if marker not in done:
                done.append(marker)
            for key in keys:
                if key in g.GRID and tag == "g4f_main1":
                    lines.append(f"complete, skipped {key}")
                else:
                    lines.extend((f"start {key} after 0 epochs", f"complete {key} 200 epochs"))
                if key == g.FAILED:
                    lines.extend(("Traceback (most recent call last):", "ValueError: " + g.REASON))
                else:
                    lines.append(f"verified {key}")
            put(d / file, "\n".join(lines) + "\n")
        if tag == "g4f_grid0":
            done *= 2
        put(d / "batch.log", "\n".join(done))
    for name in g.FAILURE_LOGS:
        monkeypatch.setitem(g.FAILURE_LOGS, name, g.sha256(log / "g4f_main0" / name))


def test_progress(gate, tmp_path, monkeypatch):
    prepare_logs(gate, tmp_path, monkeypatch)
    assert gate.progress(tmp_path, secondary=False) == gate.receipt(secondary=False)
    assert gate.progress(tmp_path, secondary=True) == gate.receipt(secondary=True)
    # 核心队列与二级没有时间依赖，但二级也不能伪造隔离项已通过的标识。
    late = tmp_path / "logs" / gate.SECOND / "exit"
    late.unlink()
    gate.progress(tmp_path, secondary=False)
    with pytest.raises(ValueError):
        gate.progress(tmp_path, secondary=True)
    for path, extra in [
            ("logs/g4f_tail0/tail-0.log", "verified " + gate.FAILED),
            ("logs/g4f_main1/plus-7.log", "verified plus-grid-s805-T0"),
            ("logs/g4f_grid0/grid-0.status", "1"),
            ("logs/g4f_main0/exit", "0"),
            ("logs/g4f_main1/batch.sh", "changed"),
            ("logs/g4f_tail0/batch.log", "\ndone tail failures=1"),
            ("logs/g4f_main0/snn-0.log", "later edit"),
            ("training/plus-grid-s802-T0.json", "changed"),
            ("models/" + gate.FAILED + "/last.pt", "changed")]:
        p = tmp_path / path
        old = p.read_bytes()
        p.write_bytes(old + extra.encode())
        with pytest.raises(ValueError):
            gate.progress(tmp_path, secondary=False)
        p.write_bytes(old)
    put(tmp_path / "begun" / (gate.GRID[0] + ".json"), "new")
    with pytest.raises(ValueError):
        gate.progress(tmp_path, secondary=False)


def with_history(entry):
    n = max(entry["selected_epoch"], 10)
    return dict(entry, history=[dict(train_loss=1., train_score=66., val_score=entry["val_score"])]*n,
                epochs=n, elapsed_seconds=12., windows=[[0, 1, 2]])


def failed_example(q, gate, root, monkeypatch):
    from gin_mechanism import Case
    from gin_mech_probe import packed_bits
    c = Case("gin", "spost", 801)
    row = dict(key=c.key, commit=gate.RUN, card=0, selected_epoch=150, shuffle=["base"],
               weights_sha256=gate.PRESERVED["best"], val_score=61.)
    row = with_history(row)
    value = dict(n=5000, correct=3049, confidence=.5, ce=1., logit_rms=.2,
                 bits=packed_bits(np.arange(5000) < 3049))
    train = dict(n=45000, correct=35000, confidence=.5, ce=1., logit_rms=.2)
    point = dict(n=1, silent=0, saturated=None, histogram=None, mean=.6, rms=.6)
    activities = dict(graphs=512, layers={str(i): point for i in range(8)},
                      blocks={str(i): {"output": .6} for i in range(4)})
    rec = dict(**q.original.identity(gate.RUN, c, row), card=0, last_sha256=gate.PRESERVED["last"],
               start_ns=1, end_ns=2, train=train, val=value, activities=activities)
    file = c.key + ".json"
    p = root / "probes" / file
    put(p, json.dumps(rec))
    put(root / "begun" / file, json.dumps(dict(commit=gate.RUN, probe=gate.sha256(p))))
    event = dict(mode="original", commit=gate.RUN, card=0, key=c.key, probe=gate.sha256(p),
                 last_sha256=rec["last_sha256"], weights_sha256=rec["weights_sha256"],
                 state_unchanged=True,
                 passes=[dict(inputs="f"*64, logits=f"{j:064x}", index=j, max_change=0.,
                              correct=value["correct"], bits=value["bits"]) for j in range(1, 11)])
    put(root / "replays" / file, json.dumps(event))
    return p, c, row, event


def test_original_fails_and_quarantine_rejects_other_damage(gate, tmp_path, monkeypatch):
    import gin_mech_quarantine as q
    p, c, row, event = failed_example(q, gate, tmp_path, monkeypatch)
    with pytest.raises(ValueError, match=gate.REASON):
        q.original.validate_probe(p, c, row, gate.RUN)
    record = q.require_failure(p, c, row)
    assert record["replay"]["passes"] == event["passes"]
    replay = tmp_path / "replays" / p.name
    for field, value in [("index", 8), ("inputs", "d"*64), ("logits", "no"),
                         ("correct", 3048), ("bits", "00"*625), ("max_change", -1.)]:
        bad = copy.deepcopy(event)
        bad["passes"][0][field] = value
        put(replay, json.dumps(bad))
        with pytest.raises(ValueError):
            q.require_failure(p, c, row)
    put(replay, json.dumps(event))
    monkeypatch.setattr(q.original, "validate_probe", lambda *a: record)
    with pytest.raises(ValueError, match="保持原失败"):
        q.require_failure(p, c, row)


def test_spost_synthetic_reload_and_probe_hooks(gate, tmp_path):
    """固定合成图上的 CPU 保存、重载和观测钩子一致，不推及真实 GPU。"""
    import torch
    from batch_packed import synthetic
    from gin_inputs import make_loader, packed
    from gin_mechanism import Case, build
    from gin_mech_probe import Activities
    from gin_learn import optimizer, seed_all
    from gnn2snn.teachers.engine import epoch_pass

    torch.set_num_threads(1)
    c = Case("gin", "spost", 801)
    seed_all(c.seed)
    cfg = c.config()
    cpu = torch.device("cpu")
    batches = list(make_loader(packed(synthetic(19, 1622)), 8, pin=False))
    model = build(c, cfg)
    opt, _ = optimizer(model, cfg)
    epoch_pass(model, batches, cfg, cpu, opt)
    expected = []
    handle = model.register_forward_hook(lambda mod, args, out: expected.append(out.detach().clone()))
    result = epoch_pass(model, batches, cfg, cpu)
    handle.remove()
    assert len(expected) == 3
    original = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    assert len([k for k in original if "residual_bn." in k]) == 12
    torch.save(original, tmp_path / "test.pt")
    fresh = build(c, cfg)
    fresh.load_state_dict(torch.load(tmp_path / "test.pt", weights_only=True), strict=True)
    fresh.eval()
    with torch.no_grad():
        for observed in (False, True):
            tracker = Activities(fresh, "spost") if observed else None
            actual = [fresh(b).clone() for b in batches]
            if tracker:
                tracker.finish()
            assert all(torch.equal(x, y) for x, y in zip(expected, actual, strict=True))
            correct = sum(int((z.argmax(-1) == b.y.reshape(-1)).sum())
                          for z, b in zip(actual, batches, strict=True))
            assert result["score"] == 100 * correct / 19
            assert all(torch.equal(original[k], v) for k, v in fresh.state_dict().items())


def test_synthetic_preflight_seal_report_and_forward_binding(gate, tmp_path, monkeypatch):
    """贯通 192 项矩阵，替代原训练有效性和服务器环境；不读实际分数或权重。"""
    from contextlib import nullcontext
    import gin_mech_quarantine as q
    import gin_mech_forward as audit
    import gin_mech_run as old
    import gin_mech_probe as probe
    from gin_mech_repeat import FIRST
    from gin_mechanism import cases

    import report_gin_mechanism as report
    from gin_mech_budget import estimate

    root = tmp_path / "archive"
    head = report.ARCHIVE
    meta = old.metadata(gate.RUN, estimate({"astrong": 1., "sstrong": 2.}), 0)
    put(root / "registration.json", json.dumps(meta))
    prepare_logs(gate, root, monkeypatch)
    p, _, row, _ = failed_example(q, gate, root, monkeypatch)
    assert gate.regular(root / 'probes' / '..' / 'registration.json').samefile(root / 'registration.json')
    rows = {}
    for i, c in enumerate(cases(), 1):
        key = c.key
        target = root / "probes" / (key + ".json")
        if not c.old:
            (root / "models" / key).mkdir(exist_ok=True, parents=True)
            put(root / "training" / target.name, str(i))
        if key == gate.FAILED:
            rows[key] = row
            continue
        # 合成锚点保持两个预注册半差，并让旧复测项首测只少答对一张。
        count = 3049
        if c.variant == "s":
            count += 194 if c.family == "gin" else -145 + int(c.seed == 805)
        r = dict(key=key, commit=gate.RUN, card=0, selected_epoch=1, weights_sha256=f"{i:064x}",
                 val_score=count/50, shuffle=["base"])
        r = with_history(r)
        rows[key] = r
        base = json.loads(p.read_bytes())
        base.update(old.identity(old.PRIOR_CODE if key in old.ORIGINALS else gate.RUN, c, r))
        base["last_sha256"] = "b"*64
        raw = count - int(key == FIRST)
        base["val"].update(correct=raw, bits=probe.packed_bits(np.arange(5000) < raw))
        n = 8 if c.family == "gin" else 21
        base["activities"]["layers"] = {str(j): base["activities"]["layers"]["0"] for j in range(n)}
        base["activities"]["blocks"] = {str(j): {"output": .6} for j in range(c.config().layers)}
        put(target, json.dumps(base))
        if key == FIRST:
            from gin_mech_repeat import DIAGNOSTIC
            event = json.loads((root / "replays" / p.name).read_bytes())
            event.update(commit=DIAGNOSTIC, key=key, probe=gate.sha256(target),
                         last_sha256=base["last_sha256"], weights_sha256=r["weights_sha256"])
            for attempt in event["passes"]:
                attempt.update(correct=count, bits=probe.packed_bits(np.arange(5000) < count))
            put(root / "replays" / target.name, json.dumps(event))
    for name in ("training", "probes", "replays", "begun"):
        path = root / name / p.name
        monkeypatch.setitem(gate.PRESERVED, name, gate.sha256(path))
    for k in gate.EARLY:
        monkeypatch.setitem(gate.EARLY, k, gate.sha256(root / k))
    monkeypatch.setattr(q, "validate_legacy", lambda *a: None)
    monkeypatch.setattr(old, "validate_legacy", lambda *a: None)
    monkeypatch.setattr(old, "check_pair", lambda *a: None)
    monkeypatch.setattr(old, "row_for", lambda root, c, commit: {k: v for k, v in rows[c.key].items()})
    monkeypatch.setattr(old, "weights", lambda *a: (None, gate.PRESERVED["last"]
                                                   if a[2].key == gate.FAILED else "b"*64))
    put(root / "anchors.json", json.dumps(old.inventory(root, meta, old_only=True)[0]))
    monkeypatch.setattr(q, "audit_sources", lambda: head)
    monkeypatch.setattr(q.guard, "personal_dir", lambda: tmp_path)
    monkeypatch.setattr(q.guard, "thread_counts", lambda: None)
    monkeypatch.setattr(q.guard, "held_locks", lambda *a: nullcontext())
    monkeypatch.setattr(old, "registry", lambda *a: (root, meta))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(sys, "argv", ["program", "preflight"])
    q.main()
    assert not (root / "seal.json").exists()
    monkeypatch.setattr(sys, "argv", ["program", "seal"])
    q.main()
    with pytest.raises(FileExistsError):
        q.main()
    frozen = q.read(root / "seal.json")
    assert frozen["verified"] == 191 and set(frozen["quarantine"]) == {gate.FAILED}
    assert frozen["files"][gate.FAILED]["status"] == "quarantined"
    assert len(q.checked(root, meta, head)) == 192
    with pytest.raises(ValueError, match="带隔离"):
        q.checked(root, meta, "d"*40)
    # 不替换封存核验函数，完整经过 192 份清单、22 份锚点和一次性报告入口。
    evaluate = report.evaluate
    monkeypatch.setattr(report, "evaluate", lambda *a, **kw: evaluate(*a, **kw, draws=128))
    argv = ["report", "--root", str(root)]
    monkeypatch.setattr(sys, "argv", argv)
    report.main()
    monkeypatch.setattr(sys, "argv", argv+["--check"])
    report.main()
    result = q.read(root / "summary.json")
    assert result["activities"]["gin"]["spost"]["failed"] == [gate.FAILED]
    assert result["tests"][2]["verdict"] == "quarantined"
    assert len(result["tests"]) == 6 and result["totals"]["new"] == 170
    monkeypatch.setattr(audit, "checked_weight", lambda *a: None)
    check = audit.bound(root, meta, head=head)
    assert len(check["weights"]) == 22 and gate.FAILED not in check["weights"]
    with pytest.raises(ValueError, match="封存与清单"):
        audit.bound(root, meta, head="f"*40)
    file = root / "training" / "gin-sd10-s801-T8.json"
    put(file, "changed")
    monkeypatch.setattr(sys, "argv", argv+["--check"])
    with pytest.raises(ValueError, match="封存后有改动"):
        report.main()
    with pytest.raises(ValueError, match="带隔离"):
        q.checked(root, meta, head)
