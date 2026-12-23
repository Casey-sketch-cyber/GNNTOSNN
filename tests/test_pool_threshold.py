"""03c 联合选档和训练图锁定。"""

import itertools
from types import SimpleNamespace

import pytest
import torch

from conftest import ROOT, make_model, small_batch
from gnn2snn.convert.attribution import GROUPS, prepare
from gnn2snn.convert.if_threshold import fit_thresholds
from gnn2snn.convert.pool_search import (TIE, choose_pooled, contributions, gram_losses, joint,
                                         single, unique_vectors)
from gnn2snn.convert.pool_threshold import PoolErrors, calibrate_pool, readout, sites
from gnn2snn.stage1 import groups


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))


def brute(s, scale):
    """直接逐图求和，保留重复列和全部交叉项。"""
    cost = {}
    for idx in itertools.product(range(s.size(1)), repeat=4):
        v = sum(s[g, j] for g, j in enumerate(idx))
        cost[idx] = v.square().sum().item()
    band = min(cost.values()) + 1.e-12*scale
    answer = min((k for k, v in cost.items() if v <= band), key=lambda k: (sum(k), k))
    return list(answer), cost[answer]


@pytest.mark.parametrize("n", (1, 3, 5))
def test_gram_search_matches_all_combinations(n):
    from pool_threshold_reference import enumerate_channel

    s = torch.randn(7, 4, n, 13, dtype=torch.double)
    s[:, 1] = 0
    if n > 1:
        s[:, 2, -1] = s[:, 2, 0]
    scale = torch.arange(1., 8., dtype=torch.double)
    k = joint(s, scale)
    assert (k[1] == 0).all()
    valid = unique_vectors(s)
    assert valid[:, :, 0].all()
    gram = gram_losses(s, valid)
    for i in range(len(s)):
        expected, exact = brute(s[i], float(scale[i]))
        assert k[:, i].tolist() == expected == enumerate_channel(s[i].numpy(), float(scale[i]))
        row = sum(j * n**p for j, p in zip(expected, (3, 2, 1, 0), strict=True))
        assert abs(exact-gram[i, row]) < TIE * scale[i]
        common = s[i].sum(0).square().sum(1).min().item()
        assert exact <= common + TIE*scale[i]


def test_cross_terms_and_tie_order():
    s = torch.zeros(4, 4, 3, 1, dtype=torch.double)
    s[0, 0, :, 0] = torch.tensor([1., 3., 2.])
    s[0, 1, :, 0] = torch.tensor([1., -3., 2.])
    s[1, :2, :, 0] = torch.tensor([[1., -1., 3.], [1., -1., 4.]])
    s[2, 0, :, 0] = torch.tensor([.8e-6, 0., 2.])
    s[3, 0, :, 0] = torch.tensor([1.2e-6, 0., 2.])
    k = joint(s, torch.ones(4))
    # 逐组各选 0 会错过正负相抵的解；同和时按组号的字典序。
    assert k.T.tolist() == [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]]
    assert torch.equal(k[0, 2:], single(s[2:, 0], torch.ones(2)))
    with pytest.raises(ValueError):
        joint(s * float("nan"), torch.ones(4))


def test_empty_group_zero_and_mean_pool():
    from pool_threshold_reference import reference_selection

    b = SimpleNamespace(batch=torch.tensor([0, 0, 1, 1, 1]), ptr=torch.tensor([0, 2, 5]), num_graphs=2)
    target = torch.rand(5, 3, dtype=torch.double)
    target[:, -1] = 0
    xs = [torch.randn_like(target) for _ in range(4)]
    labels = torch.tensor([0, 3, 3, 0, 3])
    _, sums, _ = contributions(xs, target, labels, b.batch, b.ptr.diff(), mean=False)
    _, means, _ = contributions(xs, target, labels, b.batch, b.ptr.diff(), mean=True)
    assert torch.equal(means, sums/b.ptr.diff())
    for avg in (True, False):
        level, k = choose_pooled(xs, target, labels, b, mean=avg)
        ref, rc = reference_selection(xs, target, labels, b, avg)
        assert torch.equal(k, rc) and torch.equal(level, ref)
        all_nodes, _ = choose_pooled(xs, target, None, b, mean=avg)
        assert torch.equal(level[1], all_nodes) and torch.equal(level[2], all_nodes)
        assert (k[:, 2] == 0).all() and (level[:, 2] == .001).all()


def test_uses_calibration_mean_only():
    b = SimpleNamespace(batch=torch.tensor([0, 1]), ptr=torch.tensor([0, 1, 2]), num_graphs=2)
    ref = {"embed.7": torch.tensor([[1.], [2.]])}
    obs = PoolErrors("mlp", b, ref, {"embed.7": ref["embed.7"]+1})
    obs(b, ref, {"embed.7": ref["embed.7"]+3})
    assert obs.report()["embed.7"] == dict(raw=18/5, corrected=8/5)


@pytest.mark.parametrize("kind", ["gin", "mlp"])
@torch.no_grad()
def test_prefix_all_equal_and_reference(kind):
    from pool_threshold_reference import mlp

    b = small_batch("mnist-sp")
    ids = torch.arange(b.num_graphs)
    b.edge_index = torch.empty((2, 0), dtype=torch.long)
    model = make_model("mnist-sp", kind).double().eval()
    if kind == "mlp":
        ref, _ = mlp(model.state_dict(), b)
        assert torch.equal(model(b), ref)
    a = prepare(model, b, ids, 0, {"A": GROUPS})
    prev, levels, _ = fit_thresholds(model, b, ids, 0, a)
    locked = dict(new=vars(prev), levels=levels)
    plan, ks, errors = calibrate_pool(model, b, ids, 0, a, locked)
    for g in GROUPS:
        assert errors[g] == errors["channel"]
        for name in sites(kind)[1]:
            assert torch.equal(ks[g][name], levels[g][name])
        for name in plan.tables[g]:
            assert torch.equal(plan.tables[g][name], plan.tables["channel"][name])
    labeled = b.clone()
    labeled.y = torch.zeros(len(ids), dtype=torch.long)
    result, info = readout(model, b, [(ids, labeled)], plan)
    assert set(result) == set(GROUPS) and set(info) == set(sites(kind)[0])
    with pytest.raises(ValueError):
        calibrate_pool(model, labeled, ids, 0, a)


@pytest.mark.parametrize("kind", ["gin", "mlp"])
@torch.no_grad()
def test_full_independent_gin_and_mlp(kind):
    from dataclasses import replace
    from torch_geometric.data import Data
    from gnn2snn.teachers import Teacher
    from gnn2snn.stage1 import batch_of
    from pool_threshold_reference import pooled_check

    model = Teacher(replace(make_model("mnist-sp", kind).cfg, width=6)).eval().double()
    degrees = [5]*3 + [7]*4 + [10]*4 + [12]
    edges = torch.tensor([(i, j) for j, n in enumerate(degrees) for i in range(n)]).T.contiguous()
    data = [Data(x=torch.randn(12, 3), edge_index=edges, y=torch.tensor([i])) for i in range(6)]
    cal, dev = torch.arange(4), torch.arange(4, 6)
    b = batch_of(data, cal, "cpu", torch.double)
    old = prepare(model, b, cal, 0, {"A": GROUPS})
    assert groups(b, old.bounds, 0, "train", cal)["degree"].unique().tolist() == [0, 1, 2, 3]
    first, ks, _ = calibrate_pool(model, b, cal, 0, old)
    expected, selected, errors = pooled_check(model.state_dict(), kind, data, cal, dev)
    batches = [(dev, batch_of(data, dev, "cpu", torch.double, True))]
    results, _ = readout(model, b, batches, first)
    for g in GROUPS:
        assert abs(errors[g] - results[g]["error"]) < 1.e-10
        for name in expected[g]:
            assert torch.equal(expected[g][name], first.tables[g][name])
            assert torch.equal(selected[g][name], ks[g][name])


def fake_pool():
    from test_if_threshold import synthetic
    from gnn2snn.pool_threshold_gate import METHODS
    import copy

    rows = synthetic()
    for row in rows:
        kind = "mlp" if row["cell"].endswith("mlp") else "gin"
        for x in row["rows"]:
            x.update(node=copy.deepcopy(x["old"]), pooled={
                name: {k: dict(raw=.3, corrected=.1) for k in sites(kind)[0]} for name in METHODS})
            x["cal_error"]["node"] = dict(x["cal_error"]["old"])
    return rows


def test_three_baselines_and_two_kinds_of_absolute_bias():
    from gnn2snn.pool_threshold_gate import assess
    from report_pool_threshold import summary

    rows = fake_pool()
    a = assess(rows)
    assert a["verdicts"]["primary"] and a["mechanism"]["supported"]
    for row in rows:
        for r in row["rows"]:
            if row["cell"] == "cifar10-sp/gin":
                r["node"]["channel"]["error"] = .5
                r["new"]["channel"]["layers"]["blocks.3.mlp.5"]["bias"] = (
                    .3 if row["seed"] in (41, 95) else -.3)
    b = assess(rows)
    assert b["verdicts"]["R"] and not b["verdicts"]["strong"] and not b["verdicts"]["primary"]
    assert b["families"]["original"]["R**.degree"] == pytest.approx(-.05)
    assert b["mechanism"]["signed"] == 0 and b["mechanism"]["mean_absolute"] == .3
    report = dict(commit="some", debug=b, confirmation=None, differences={"a": 0.},
                  max_replay_difference=dict(old=0., node=0.),
                  choices=dict.fromkeys(GROUPS, dict(count=1, first=0., last=0., floor=0.)))
    assert "未运行" in summary(report)
    assert "尚未运行" in summary(dict(report, debug=a))
    assert "未运行" not in summary(dict(report, debug=a, confirmation=b))
    rows[0]["rows"][0]["pooled"]["old"]["blocks.1.mlp.5"]["raw"] = float("nan")
    with pytest.raises(ValueError):
        assess(rows)


def test_no_unlock_without_pass_and_public_hashes(tmp_path, monkeypatch):
    from argparse import Namespace
    import pool_threshold_io as io
    from pool_threshold import run

    for phase in ("val", "test", "validation", "check"):
        with pytest.raises(ValueError, match="训练图"):
            run(Namespace(phase=phase))
    with pytest.raises(FileNotFoundError):
        io.release(tmp_path, "test", None)
    monkeypatch.setattr(io, "prerequisites", lambda *args: {})
    monkeypatch.setattr(io, "collect", lambda *args: ([], {"verdicts": {"primary": False}}))
    with pytest.raises(ValueError, match="禁止"):
        io.release(tmp_path, "test", None)
    monkeypatch.setattr(io, "collect", lambda *args: ([], {"verdicts": {"primary": True}}))
    monkeypatch.setattr(io, "sha256", lambda *args: "some")
    with pytest.raises(ValueError, match="公布"):
        io.release(tmp_path, "test", None)


def test_all_published_node_files_and_replay_identity():
    from attribution_io import CASES
    from pool_threshold_io import PLAN, base_record, verify_row

    for cell, seed in CASES:
        h, row = base_record(cell, seed)
        row.update(spec=PLAN, node_sha256=h, commit="fixture")
        for r in row["rows"]:
            r.update(prefix=True, node=r["new"], replay_difference=dict(old=0., node=0.),
                     replayed=dict(old=r["old"]["channel"]["error"], node=r["new"]["channel"]["error"]))
            r["cal_error"]["node"] = r["cal_error"]["new"]
        verify_row(row, "fixture", "100", cell, seed)
    row["rows"][2]["node"]["channel"]["error"] = 99.
    with pytest.raises(ValueError):
        verify_row(row, "fixture", "100", cell, seed)


def test_readout_identity():
    from torch_geometric.nn import global_add_pool
    from gnn2snn.convert.diagnosis import trace
    from gnn2snn.convert.intervene import observe

    b = small_batch("cifar10-sp")
    model = make_model("cifar10-sp", "gin").double().eval()
    y, ref = trace(model, b)
    t = {k: v.amax(0).clamp_min(.001) for k, v in ref.items()}
    pred, spikes = observe(model, b, t, "A")
    delta = torch.zeros_like(y)
    for j, k in enumerate(sites("gin")[0]):
        residual = global_add_pool(spikes[k]-ref[k], b.batch, b.num_graphs)
        weight = sum(model.heads[u].weight for u in range(j+1, 5))
        delta += residual @ weight.T
    assert torch.allclose(pred-y, delta, rtol=0, atol=1.e-10)
