"""任务 03a 的独立实现、时序重放、数据隔离及验证放行。"""
import json

import pytest
import torch
from conftest import ROOT, make_model, small_batch

from gnn2snn.attribution_gate import (C2_CASES, READINGS, SEEDS, SETS, assess, c2_verdict,
                                      enabled_by, requested)
from gnn2snn.convert.attribution import (GROUPS, LAST, activation_totals, layer_metrics,
                                        measure, prepare)
from gnn2snn.convert.diagnosis import approx, quantiles, simulate, trace
from gnn2snn.convert.intervene import _replace, mean_inputs, observe
from gnn2snn.metrics import output_error
from gnn2snn.stage1 import groups


@pytest.fixture(autouse=True)
def script_path(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))


@pytest.mark.parametrize("name", ["gin", "gin_plus", "mlp"])
@torch.no_grad()
def test_observe_equivalence(name):
    b = small_batch("cifar10-sp")
    model = make_model("cifar10-sp", name).double().eval()
    ref, acts = trace(model, b)
    theta = quantiles(acts, None, (.99,))[.99]
    for t in (1, 4):
        z, values = observe(model, b, theta, "A", t)
        assert torch.equal(z, simulate(model, b, theta, [t])[t])
        assert torch.equal(observe(model, b, theta, "Q", t)[0], approx(model, b, theta, t))
        if t == 1:
            assert torch.allclose(z, approx(model, b, theta, t), atol=1e-12, rtol=0)
    assert torch.equal(ref, model(b))
    if name != "mlp":
        x = mean_inputs(model, b, theta, 4, [0])[0]
        with model.blocks[0].register_forward_pre_hook(_replace(x)):
            observed = observe(model, b, theta, "A")[0]
        assert (z - observed).abs().max() <= 1e-12
    else:
        with pytest.raises(ValueError):
            observe(model, b, theta, "B")


@torch.no_grad()
def test_independent_block_order_and_invariant():
    from attribution_reference import gin_explicit

    model = make_model("mnist-sp", "gin").double().eval()
    b = small_batch("mnist-sp")
    _, acts = trace(model, b)
    theta = quantiles(acts, None, (.95,))[.95]
    samples = []
    with model.blocks[2].register_forward_pre_hook(lambda _, args: samples.append(args[0])):
        observe(model, b, theta, "A")
    fixed = mean_inputs(model, b, theta, 4, (2, 3))
    assert (torch.stack(samples).mean(0)-fixed[2]).abs().max() <= 1e-12
    assert (torch.stack([fixed[2]]*4).mean(0)-fixed[2]).abs().max() <= 1e-12
    with pytest.raises(ValueError):
        mean_inputs(model, b, theta, 4, (3, 2))
    for m in "ABCQL":
        z, layers = observe(model, b, theta, m)
        ref, state = gin_explicit(model.state_dict(), b, m, theta)
        assert (z-ref).abs().max() < 1e-10
        assert set(state) == set(layers) and len(layers) == 8
        assert all((state[k]-v).abs().max() < 1e-10 for k, v in layers.items())


@torch.no_grad()
def test_explicit_d15_and_terminal_sample():
    from attribution_reference import plus_explicit
    from gnn2snn.convert import convergence

    b = small_batch("cifar10-sp")
    model = make_model("cifar10-sp", "gin_plus").double().eval()
    ref, z = plus_explicit(model.state_dict(), b, 16)
    assert torch.allclose(ref, model(b), rtol=0, atol=1e-12)
    assert abs(output_error(ref, z) - convergence(model, b, (16,))[16]) <= 1e-12
    _, acts = trace(model, b)
    theta = quantiles(acts, None, (.95,))[.95]
    sample = {}
    observe(model, b, theta, "A", 16, monitor={4: lambda z, v: sample.update(z=z, v=v)})
    assert torch.equal(sample["z"], simulate(model, b, theta, [4])[4])
    assert "blocks.3.conv.gate" in sample["v"]
    assert len(sample["v"]) == 21
    assert all(not (a & d).any() for a, d in sample["v"].values())


def test_numerators_not_bucket_means():
    stats = {}
    for a, z in [(1., 0.), (2., 4.)]:
        v = torch.tensor([[a]])
        activation_totals({"a": v}, {"a": torch.tensor([[z]])},
                          {"a": (v == 1, v == 2)}, stats)
    row = layer_metrics(stats)["a"]
    assert row == dict(error=1., bias=1/3, early=.5, late=.5, early_energy=.2, late_energy=.8)


@torch.no_grad()
def test_scoring_calibration_and_guard():
    from attribution_io import dataset

    b = small_batch("mnist-sp")
    model = make_model("mnist-sp", "gin").double().eval()
    ids = torch.arange(b.num_graphs)
    modes = requested("mnist-sp/gin")
    plan = prepare(model, b, ids, 0, modes)
    b.y = model(b).argmax(1)
    methods = measure(model, [(ids, b)], "train", plan, modes)
    assert set(methods) == set("ABCQL")
    assert set(methods["B"]) == set(GROUPS)
    assert methods["A"]["channel"]["layers"][LAST]["early"] >= 0
    assert "by_degree" in methods["A"]["channel"]
    for g, table in plan.tables.items():
        from gnn2snn.convert.diagnosis import resolve
        group = groups(b, plan.bounds, 0, "train", ids)[g]
        for m in ("A", "B", "C", "Q"):
            z = observe(model, b, resolve(table, group), m)[0]
            assert (z + plan.offsets[m, g] - model(b)).mean(0).abs().max() <= 1e-10
    with pytest.raises(ValueError, match="标签"):
        prepare(model, b, ids, 0, modes)
    for split, val in (("val", False), ("test", False), ("test", True)):
        with pytest.raises(ValueError, match="调试"):
            dataset(None, {}, split, validation=val)


def synth(enabled=None):
    rows = []
    for family in SETS.values():
        for cell in family:
            modes = requested(cell, enabled)
            if not modes:
                continue
            for seed in SEEDS:
                records = []
                for c in range(3):
                    result = {}
                    for mode, selections in modes.items():
                        value = dict(A=1., B=.6, C=.55, Q=.3, L=.45)[mode]
                        result[mode] = {}
                        for g in selections:
                            e = value * (.7 if g == "degree" and mode in "BQ" else 1.)
                            result[mode][g] = dict(error=e, centered_error=e, accuracy=92.,
                                                   agreement=.95, drop=1., layers={LAST: dict(error=e)})
                    records.append(dict(c=c, methods=result))
                rows.append(dict(cell=cell, seed=seed, rows=records))
    return rows


def test_gate_separates_debug_and_validation():
    assert requested("mnist-sp/gin")["C"] == GROUPS
    assert requested("mnist-sp/gin", READINGS)["C"] == ("channel",)
    assert requested("mnist-sp/s2")["L"] == ("channel",)
    assert requested("mnist-sp/mlp") == dict(A=GROUPS, Q=GROUPS)
    checks = assess(synth())
    assert all(checks["verdicts"].values())
    assert checks["cells"]["cifar10-sp/s2"]["seeds"]["12"]["share_A"] == .25
    for i in range(1, 8):
        enabled = [v for j, v in enumerate(READINGS) if i & (1 << j)]
        result = assess(synth(enabled), enabled)
        assert set(result["verdicts"]) == set(enabled)
        assert all(result["verdicts"].values())
    assert requested("mnist-sp/s2", ["upstream"]) == {}
    assert requested("cifar10-sp/mlp", ["concentration"]) == {}
    with pytest.raises(ValueError, match="扩大"):
        assess(synth(), ["upstream"])


def test_gate_rejects_seed_and_q_shortcuts():
    rows = synth()
    for r in rows[:2]:
        for item in r["rows"]:
            item["methods"]["B"]["channel"]["error"] = 1.1
    assert not assess(rows)["verdicts"]["concentration"]
    rows = synth()
    for r in rows:
        if r["cell"].endswith("gin"):
            for c in r["rows"]:
                c["methods"]["B"]["degree"]["error"] = .6
    result = assess(rows)
    assert result["masking"] == dict(premise=True, B=False, Q=True)
    assert result["verdicts"]["masking"] is False
    for r in rows:
        for c in r["rows"]:
            c["methods"]["A"]["degree"]["error"] = .7
    assert assess(rows)["verdicts"]["masking"] is None
    assert "masking" not in enabled_by(assess(rows)["verdicts"])


def test_average_before_ratio_and_per_family():
    rows = synth()
    rows[0]["rows"][0]["methods"]["A"]["channel"]["error"] = 13.
    cell = assess(rows)["cells"]["mnist-sp/gin"]
    assert cell["scores"]["A.channel.error"] == 2.
    assert cell["effects"]["DB"] == 1-.6/2.
    rows[0]["rows"] = rows[0]["rows"][1:]
    with pytest.raises(ValueError, match="校准"):
        assess(rows)


def test_c2_classifies_each_readout():
    rows = [dict(model=m, seed=s, A1024=.0016, A4096=.0002, B1024=.0008)
            for m, s in C2_CASES]
    assert c2_verdict(rows)["verdicts"] == dict(long=True, late=True)
    rows[0].update(A4096=.0004, B1024=.0009)
    outcome = c2_verdict(rows)
    assert outcome["verdicts"] == dict(long=None, late=False)
    assert outcome["checks"]["gin/41"]["inspect"] is False
    rows[0]["A4096"] = .0005
    assert c2_verdict(rows)["checks"]["gin/41"]["inspect"] is True
    assert c2_verdict(rows, ["late"])["verdicts"] == dict(late=False)
    with pytest.raises(ValueError):
        c2_verdict(rows[:-1])


def test_one_start_and_no_implicit_release(tmp_path):
    from attribution_io import allowed, finish, start
    from attribution import compare

    filename = tmp_path / "test-record.json"
    start(filename)
    with pytest.raises(FileExistsError):
        start(filename)
    finish(filename, {"ok": True})
    assert json.loads(filename.read_text())["ok"]
    with pytest.raises(FileExistsError):
        start(filename)
    with pytest.raises(FileNotFoundError):
        allowed(tmp_path, "abc")
    assert compare(1.0005, 1.) < 1e-3
    with pytest.raises(ValueError):
        compare(1.002, 1.)


def test_scope_is_union_of_passed_readouts():
    from report_attribution import scope, summary

    assert len(scope(False, dict(concentration=True, masking=True, upstream=True))) == 32
    assert len(scope(False, dict(concentration=True, masking=False))) == 24
    assert len(scope(False, dict(upstream=True))) == 8
    assert scope(False, dict(masking=None)) == []
    assert scope(True, dict(long=True, late=False)) == [0, 1, 2]
    x = {"debug": assess(synth()), "validation": None, "c2-debug": dict(verdicts={"long": True}),
         "c2-validation": None, "commit": "abc", "differences": {"check-gin": 0., "check-plus": 0.}}
    assert "后两块集中通过" in summary(x)


def test_all_pinned_sources_have_a_metadata_match():
    from attribution_io import CASES, original, previous_c2, source

    for cell, seed in CASES:
        row = source(cell, seed)
        data = original(cell)
        meta = next(m for m in data["meta"] if m["seed"] == seed)
        assert meta["weights_sha256"] == row["weights_sha256"]
        assert meta["teacher_commit"] == row["commit"]
        assert all(len(row[k]) == 64 for k in ("config_sha256", "archive_sha256"))
        rows = [r for r in data["rows"] if r["seed"] == seed and not r["double"]]
        assert len(rows) == 3
        for r in rows:
            assert len({r["methods"][g]["4"]["q"] for g in GROUPS}) == 1
    for model, seed in C2_CASES:
        assert previous_c2(model, seed) > 1e-3
