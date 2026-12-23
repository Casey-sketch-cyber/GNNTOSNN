"""03d 合成图和锁定判据。没有真实图也能运行。"""

import copy
import json
from types import SimpleNamespace

import pytest
import torch
from torch_geometric.data import Batch, Data

from conftest import ROOT, make_model, small_batch
from gnn2snn.convert.attribution import LAST, prepare
from gnn2snn.convert.diagnosis import resolve
from gnn2snn.convert.intervene import observe
from gnn2snn.convert.static_bias import (BASES, calibrate, correction, evaluate, labels_for,
                                        parameters, readout_increment, simulate, variants)
from gnn2snn.metrics import output_error
from gnn2snn.attribution_gate import SEEDS, SETS
from gnn2snn.static_bias_gate import CHANNELS, assess, effects, mechanism, scores, verdicts
from gnn2snn.teachers.layers import incoming_sum


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))


def inputs(kind, equal=False):
    batch = small_batch("mnist-sp")
    if equal:
        batch.edge_index = torch.stack([torch.arange(len(batch.x))]*2)
    model = make_model("mnist-sp", kind).double().eval()
    ids = torch.arange(batch.num_graphs)
    base = prepare(model, batch, ids, 0, {"A": ("channel", "degree", "random")})
    return model, batch, ids, {k: base for k in BASES}


@pytest.mark.parametrize("kind", ["gin", "mlp"])
@torch.no_grad()
def test_zero_correction_preserves_events_and_scores(kind):
    model, b, ids, bases = inputs(kind)
    labels = labels_for(b, bases["node"], ids)
    for g in ("channel", "degree", "random"):
        original, values = observe(model, b, resolve(bases["node"].tables[g], labels[g]), "A")
        table, _ = parameters({"channel": "CC", "degree": "DC", "random": "RC"}[g], bases, labels)
        z, counts = simulate(model, b, table, {k: torch.zeros_like(t) for k, t in table.items()})
        assert torch.equal(z, original)
        for k, t in table.items():
            assert counts[k].dtype == torch.uint8
            assert torch.equal(counts[k], (4*values[k]/t).round().to(torch.uint8))
    # 在最后一次发放之后施加负值，当前神经元的发放与复位都不能变。
    beta = {k: torch.zeros_like(t) for k, t in table.items()}
    last = LAST if kind == "gin" else "head.3"
    beta[last].fill_(-3.)
    shifted, after = simulate(model, b, table, beta)
    assert all(torch.equal(counts[k], after[k]) for k in counts)
    assert not torch.equal(shifted, z)


def test_mean_counts_empty_group_and_signed_values():
    target = torch.tensor([[0., 1.], [1., 3.], [2., 6.]])
    levels = torch.tensor([[1., 2.], [2., 1.], [4., 1.]])
    events = torch.tensor([[4, 2], [2, 0], [3, 4]], dtype=torch.uint8)
    g = torch.tensor([0, 0, 2])
    beta = correction(target, levels, events, g)
    assert torch.equal(beta[0], torch.tensor([-.5, 1.5]))
    assert torch.equal(beta[2], torch.tensor([-1., 5.]))
    assert torch.equal(beta[1], beta[3]) and torch.equal(beta[1], correction(target, levels, events))
    with pytest.raises(ValueError):
        correction(target, levels, events + 1)
    with pytest.raises(ValueError):
        correction(target, levels, events, g+2)


def test_neighbors_use_source_groups_and_same_channel_identity():
    # 节点 2 收到入度为 0、1 的两个源节点。目标入度是 2。
    edges = torch.tensor([[0, 0, 1], [1, 2, 2]])
    d = torch.bincount(edges[1], minlength=3)
    shared = torch.full((3, 1), 2.)
    eps = .25
    assert torch.equal((1+eps)*shared + incoming_sum(shared, edges), (1+eps+d[:, None])*shared)
    group_beta = torch.tensor([[2.], [-1.], [7.]])[d]
    delta = (1+eps)*group_beta + incoming_sum(group_beta, edges)
    assert delta.squeeze().tolist() == [2.5, .75, 9.75]
    assert delta[2] != (1+eps+d[2])*group_beta[2]


@torch.no_grad()
def test_readout_equal_graph_sizes_cancel_after_output_shift():
    m, b, _, _ = inputs("gin")
    graph = b.to_data_list()[0]
    b = Batch.from_data_list([graph, Data(x=graph.x+1, edge_index=graph.edge_index)])
    beta = {f"blocks.{j}.mlp.5": torch.randn(m.cfg.width, dtype=torch.double) for j in range(4)}
    delta = readout_increment(m, b, beta)
    expected = sum(sum(m.heads[i].weight for i in range(j+1, 5)) @ beta[f"blocks.{j}.mlp.5"]
                   for j in range(4))
    assert torch.allclose(delta, graph.num_nodes*expected, atol=1e-10, rtol=0)
    ref, z = m(b), torch.randn_like(delta)
    shifted = z+delta
    before = output_error(ref, z+(ref-z).mean(0))
    after = output_error(ref, shifted+(ref-shifted).mean(0))
    assert abs(before-after) <= 1e-10


@pytest.mark.parametrize("kind", ["gin", "mlp"])
@torch.no_grad()
def test_static_full_independent_and_degree_fallback(kind):
    from static_bias_reference import reference

    m, b, ids, bases = inputs(kind)
    fitted, cal = calibrate(m, b, ids, bases)
    labels = list(labels_for(b, bases["node"], ids).values())
    target = m(b)
    assert len(fitted) == (12 if kind == "gin" else 9)
    for key, item in fitted.items():
        z, beta = reference(m.state_dict(), b, kind, key, bases, labels)
        assert item["beta"].keys() == beta.keys()
        for layer, x in beta.items():
            torch.testing.assert_close(item["beta"][layer], x, rtol=0, atol=1e-10)
            if layer.startswith("head."):
                assert x.ndim == 1
        shift = (target-z).mean(0)
        assert (item["offset"]-shift).abs().max() <= 1e-10
        assert abs(output_error(target, z+shift)-cal[key]) <= 1e-10
    test = b.clone()
    test.y = torch.arange(b.num_graphs)
    measurements = evaluate(m, b, ids, [(ids, test)], bases, fitted)
    for key, row in measurements.items():
        assert abs(row["error"]-cal[key]) <= 1e-10
    base = dict.fromkeys(BASES, .1)
    scores(dict(metrics=measurements, base=base, cal={**cal, **base}, node_last_corrected=.2), kind)
    with pytest.raises(ValueError):
        calibrate(m, test, ids, bases)
    m, b, ids, bases = inputs(kind, True)
    plans, cal = calibrate(m, b, ids, bases)
    for k in ("DC", "RC", "DD", "RR", "CD", "CR"):
        assert cal[k] == cal["CC"]
        assert torch.equal(plans[k]["offset"], plans["CC"]["offset"])


def test_six_way_minimum_and_auxiliary_cannot_replace_main():
    values = {k: 1. for k in (*BASES, *variants("gin"))}
    values.update(DC=.75, old_CC=.8, CD=.3, DD=.1)
    scores = {f"{k}.error": x for k, x in values.items()} | {f"cal.{k}": x for k, x in values.items()}
    z = effects(scores)
    assert len(CHANNELS) == 6 and z["R.degree"] == .25 and z["strong.degree"] == .0625
    assert z["strong.DD"] == .875 and z["DD_vs_DC"] == pytest.approx(1-.1/.75)
    result = verdicts(dict.fromkeys(("original", "specified", "mlp"), z))
    assert result["R"] and not result["primary"] and not result["strong"]
    with pytest.raises(ValueError):
        effects(dict(scores, **{"old.error": 0}))


def test_transfer_is_not_support_and_mechanism_needs_both():
    s = {"CC.error": .19, "old.error": .2, "C_out.error": .20, f"CC.{LAST}.bias": -.03,
         "CC.abs_bias": .06, f"CC.pool.{LAST}.corrected": .25, "node_last_corrected": .23}
    data = dict(scores=s, effects={"D_ch": .10})
    assert mechanism(data)["supported"]
    s["CC.error"] = .191
    assert mechanism(data)["transfer"] and not mechanism(data)["supported"]
    s["C_out.error"], s["old.error"] = .3, .18
    assert not mechanism(data)["supported"]


def cases():
    def row(kind, i, c):
        layers = ({f"blocks.{j}.mlp.{k}" for j in range(4) for k in (2, 5)} if kind == "gin"
                  else {f"embed.{j}" for j in (1, 3, 5, 7)} | {"head.1", "head.3"})
        pool = {k for k in layers if k.endswith((".mlp.5", "embed.7"))}
        values = {k: 5. for k in (*variants(kind), *BASES)}
        # 先求 E 均值为 2.5，先求相对降幅则会得到不同的结果。
        values.update(CC=1.+i, RC=1.+i, DC=2.25 if kind == "mlp" else 1.75)
        metrics = {
            k: dict(error=values[k], agreement=.5, drop=-.1, accuracy=80., centered_error=.4,
                    layers={n: dict(error=.1, bias=.05*(-1)**i) for n in layers},
                    pool={n: dict(raw=.2, corrected=.15) for n in pool},
                    by_degree={n: {"4": [.5, -.1, 30, .4]} for n in layers | {"all"}})
            for k in variants(kind)}
        return dict(c=c, metrics=metrics, base={k: values[k] for k in BASES}, cal=values,
                    node_last_corrected=.23)

    return [dict(cell=cell, seed=seed, rows=[row("mlp" if family == "mlp" else "gin", i, c)
                                             for c in range(3)])
            for family, names in SETS.items() for cell in names for i, seed in enumerate(SEEDS)]


def test_complete_report_means_and_rejections():
    from report_static_bias import summary

    rows = cases()
    data = assess(rows)
    assert data["families"]["original"]["R.degree"] == pytest.approx(.3)
    assert data["cells"]["cifar10-sp/gin"]["seeds"]["41"]["effects"]["R.degree"] == -.75
    assert data["mechanism"]["signed"] == 0
    assert data["mechanism"]["mean_absolute"] == .05
    assert data["verdicts"]["primary"]
    result = dict(commit="a"*40, debug=data, confirmation=None, max_replay_difference=0,
                  differences={"a": 1e-11}, gpu_cpu_max=dict(beta=.1, offset=.01, error=.001))
    report = summary(result)
    assert "30.000%" in report and "尚未运行" in report and "RR 对 RC" in report
    for bad in (rows[:-1], rows + rows[:1], [dict(rows[0], seed=95), *rows[1:]]):
        with pytest.raises(ValueError):
            assess(bad)
    rows[0]["rows"][0]["metrics"]["RC"]["error"] = float("inf")
    with pytest.raises(ValueError):
        assess(rows)
    rows[0]["rows"][0]["metrics"].pop("RC")
    with pytest.raises(ValueError):
        assess(rows)
    rows[0]["rows"].pop()
    with pytest.raises(ValueError):
        assess(rows)


def test_strict_random_and_mlp_boundaries():
    values = {"R.degree": .2, "strong.degree": .2, "R.random": .09999, "strong.random": .09999}
    groups = dict(original=values, specified={**values, "R.random": .1},
                  mlp={**values, "R.degree": .1})
    v = verdicts(groups)
    assert v["primary"] and not v["P1"] and not v["P2"]
    groups["original"]["strong.random"] = .1
    assert not verdicts(groups)["primary"]


def test_lock_readout_rejects_overwrite_and_corruption(tmp_path):
    import static_bias_io as io

    plans = {k: dict(beta={LAST: torch.arange(3.)}, offset=torch.ones(2)) for k in variants("gin")}
    path = tmp_path / "x.pt"
    sig = io.freeze(path, plans)
    io.check_hashes(sig, "gin")
    actual = io.restore(path, sig, "cpu")
    assert io.max_difference(plans["C_out"], actual["C_out"]) == dict(beta=0., offset=0.)
    with pytest.raises(FileExistsError):
        io.freeze(path, plans)
    for field in ("beta_sha256", "offset_sha256"):
        bad = copy.deepcopy(sig)
        bad["versions"]["C_out"][field] = "0"*64
        with pytest.raises(ValueError):
            io.restore(path, bad, "cpu")
    bad = copy.deepcopy(sig)
    del bad["versions"]["D_out"]
    with pytest.raises(ValueError):
        io.check_hashes(bad, "gin")
    actual["R_out"]["offset"][0] = torch.nan
    with pytest.raises(ValueError):
        io.max_difference(plans["R_out"], actual["R_out"])
    with pytest.raises(ValueError):
        io.signatures(actual)
    path.write_bytes(path.read_bytes() + b"x")
    with pytest.raises(ValueError):
        io.restore(path, sig, "cpu")


def test_101_requires_pass_and_exact_release(monkeypatch, tmp_path):
    import static_bias as runner
    import static_bias_io as io

    for bad in ("val", "test", "debug", "102"):
        with pytest.raises(ValueError):
            runner.run(SimpleNamespace(phase=bad))
    verdict = dict(primary=False)
    rows = ["fixed"]
    monkeypatch.setattr(io, "prerequisites", lambda *args: None)
    monkeypatch.setattr(io, "collect", lambda *args: (rows, dict(verdicts=verdict)))
    monkeypatch.setattr(io, "manifest", lambda *args: [{"record": "fixed", "tables": ["x"]}])
    path = tmp_path / "published-100.json"
    path.write_text(json.dumps(io.manifest()), encoding="utf8")
    with pytest.raises(ValueError, match="100 未通过"):
        io.release(tmp_path, "dummy", path)
    verdict["primary"] = True
    assert io.release(tmp_path, "dummy", path) == rows
    path.write_text('[{"record":"fixed","tables":["changed"]}]', encoding="utf8")
    for src in (None, path):
        with pytest.raises(ValueError, match="先公开"):
            io.release(tmp_path, "dummy", src)


def test_published_source_chain():
    import static_bias_io as io

    for cell, seed in io.CASES:
        files, first, prior = io.source(cell, seed)
        assert len(files) == 2 and len(first) == len(prior["rows"]) == 3
        for row in prior["rows"]:
            cal, base = io.old_metrics(row)
            assert set(cal) == set(base) == set(BASES)
            assert min(base.values()) > 0


def test_all_33_checks_must_be_present_and_finite(tmp_path):
    import static_bias_io as io

    commit = "d" * 40
    for i, cell in enumerate(io.CHECKS):
        path = tmp_path / f"check-{i}.json"
        r = io.read(io.POOL / path.name)
        r.update(commit=commit, spec=io.PLAN, sources=io.source(cell, 41)[0], max_difference=1e-10)
        bounds = io.source(cell, 41)[2]["rows"][0]["bounds"]
        r.update(supplement=io.SUPPLEMENT, group_check=dict(bounds=bounds, recomputed=bounds,
                 floors=[6, 8, 10], max_difference=0, different_nodes=0, nodes=1))
        r["checks"] = {k: dict(actual=.1, independent=.1, error=0., beta=1e-10, offset=0.)
                       for k in variants(r["model"])}
        r["locked"] = dict(file_sha256="0"*64, versions={
            k: dict(beta_sha256="1"*64, offset_sha256="2"*64) for k in r["checks"]})
        path.write_text(json.dumps(r), encoding="utf8")
    assert len(io.prerequisites(tmp_path, commit)) == 3
    for bad in (dict(supplement="a"*40), dict(group_check={**r["group_check"], "different_nodes": 2}),
                dict(max_difference=0.), dict(input_sha256=[]), dict(c=1), dict(validation=True),
                dict(commit="c"*40), dict(checks={}), dict(checks={**r["checks"], "CC": {
                    **r["checks"]["CC"], "offset": 1.01e-10}}, max_difference=1.01e-10)):
        path.write_text(json.dumps({**r, **bad}), encoding="utf8")
        with pytest.raises(ValueError):
            io.prerequisites(tmp_path, commit)


@torch.no_grad()
def test_batching_preserves_full_graph_energy():
    m, b, ids, bases = inputs("gin")
    plans, _ = calibrate(m, b, ids, bases)
    b2 = b.clone()
    b2.y = torch.arange(b2.num_graphs)
    full = evaluate(m, b, ids, [(ids, b2)], bases, plans)
    parts = [(ids[j:j+1], Batch.from_data_list([g])) for j, g in enumerate(b2.to_data_list())]
    for i, (_, graph) in enumerate(parts):
        graph.y = b2.y[i:i+1]
    split = evaluate(m, b, ids, parts, bases, plans)
    for k in plans:
        for field in ("error", "centered_error", "accuracy", "drop", "agreement"):
            assert full[k][field] == pytest.approx(split[k][field], abs=1e-10)
        for layer in full[k]["pool"]:
            assert full[k]["pool"][layer] == pytest.approx(split[k]["pool"][layer], abs=1e-10)


def test_cpu_cross_device_bounds_and_fail_closed(monkeypatch):
    import gnn2snn.convert.static_bias as convert
    import static_bias_io as io

    _, b, _, bases = inputs("gin")
    bases = {k: copy.copy(v) for k, v in bases.items()}
    v = torch.tensor([6.1, 8., 10.5], dtype=torch.double)
    for p in bases.values():
        p.bounds = v.clone()
    now = v.clone()
    monkeypatch.setattr(convert, "limits", lambda _: now)
    convert.locked_groups(b, bases)
    now[1] += 1e-14
    check = {}
    convert.locked_groups(b, bases, check)
    assert check["different_nodes"] == 0 and 0 < check["max_difference"] < 1e-10
    assert check["nodes"] == b.num_nodes and check["floors"] == [6, 8, 10]
    io.verify_groups(check, v.tolist())
    for override in (dict(floors=[6, 7, 10]), dict(different_nodes=1), dict(max_difference=0.),
                     dict(bounds=[]), dict(nodes=0), dict(recomputed=[6.1, 8.-1e-14, 10.5])):
        with pytest.raises(ValueError):
            io.verify_groups({**check, **override}, v.tolist())
    with pytest.raises(ValueError):
        convert.locked_groups(b, bases)
    narrow = b.clone()
    narrow.x = narrow.x.float()
    with pytest.raises(ValueError):
        convert.locked_groups(narrow, bases, {})
    for values in ([6.1, 8.-1e-14, 10.5], [6.9, 8., 10.5], [6.1, 8., 10.5+1.1e-10],
                   [6.1, float("nan"), 10.5], [6.1, 8.]):
        now = v.new_tensor(values)
        with pytest.raises(ValueError):
            convert.locked_groups(b, bases, {})
    now = v
    bases["old"].bounds[0] += 1e-14
    with pytest.raises(ValueError, match="锁表"):
        convert.locked_groups(b, bases, {})


def test_published_reduction_and_shared_teacher_accuracy():
    import audit_static_bias as audit

    data = audit.compute(audit.ROOT)
    assert data == audit.read(audit.ROOT / "sensitivity.json")
    assert data["101"] is None
    tables = data["rounds"]
    for key, cases_by_name in tables["datasets"].items():
        assert len(cases_by_name) == 4
        teachers = tables["teachers"][key]
        assert set(teachers) == {str(i) for i in SEEDS}
        for row in cases_by_name.values():
            assert row["drop"]+row["accuracy"] == pytest.approx(sum(teachers.values()) / 4)
    groups = audit.read(audit.ROOT / "assessment.json")["debug"]
    for key in ("mnist-sp", "cifar10-sp"):
        z = tables["datasets"][key]["03d"]
        cell = groups["cells"][key+"/gin"]
        assert z["accuracy"] == pytest.approx(cell["scores"]["DC.accuracy"])
        assert z["drop"] == pytest.approx(cell["scores"]["DC.drop"])
    assert tables["overall"]["03d"]["reduction"] == pytest.approx(groups["families"]["original"]["R.degree"])


@pytest.mark.parametrize("increment, expected", [(-.1, "准确率不一致"), (.1, "无法还原")])
def test_different_teacher_counts_rejected(monkeypatch, increment, expected):
    import audit_static_bias as audit

    read = audit.read

    def modified(path):
        row = read(path)
        if "static-bias" in path.parts:
            row["rows"][1]["metrics"]["DC"]["drop"] += increment
        return row

    monkeypatch.setattr(audit, "read", modified)
    with pytest.raises(ValueError, match=expected):
        audit.compare_rounds(audit.ROOT)
