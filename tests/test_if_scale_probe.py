"""04n 合成测试。只在服务器运行，不加载真实数据。"""
import sys

import pytest
import torch
from conftest import ROOT
from torch import nn

sys.path.insert(0, str(ROOT/"scripts"))
from batch_packed import equal_inputs, synthetic
from gin_dose_data import checked
from gin_inputs import packed
from gin_learn import parameters
from gnn2snn.teachers.state import seed_all, sha256
from if_scale_data import (AT, GRID, PLAN, PLAN_SHA, SEEDS, Probe, batches, construct,
                           head_keys, indices, partition)
from if_scale_probe import deterministic_train, divisors, finite, measure, snapshot, variations, warm
from if_scale_rule import aggregate, choose, decide, degenerate, means
from run_if_scale_probe import jobs


def test_plan_split_and_schedule(tmp_path):
    assert sha256(PLAN) == PLAN_SHA
    y = torch.arange(10).repeat(60)
    f, u = indices(y, 8)
    assert torch.equal(y[u].bincount(), torch.full((10,), 8))
    assert all(torch.equal(a, b) and torch.all(a.diff() > 0) for a, b in zip((f, u), indices(y, 8)))
    data = packed(synthetic(600, 2222))
    dest = tmp_path/"F.pt"
    record = partition(data, f, dest)
    equal_inputs(checked(dest, record)(list(range(20))), data(f[:20]))
    assert batches().unique().numel() == 136*128 and int(batches().max()) < 35000
    assert len(set(jobs(0)+jobs(1))) == 32
    assert all((j.seed+1) % 2 == c for c in (0, 1) for j in jobs(c))
    with pytest.raises(ValueError):
        indices(y, 60)
    with pytest.raises(ValueError):
        Probe("gin", "temp", 911)


@pytest.mark.parametrize("f", ["gcn", "gin"])
def test_train_bn_and_pair(f):
    device = torch.device("cpu")
    data = packed(synthetic(12, 723))
    batch = data(list(range(12)))
    initial = []
    for kind in ("a", "s"):
        seed_all(1001)
        job = Probe(f, kind, 1001)
        model = construct(job)
        assert head_keys(f) <= set(dict(model.named_parameters()))
        initial.append(parameters(model))
        state = snapshot(model)
        old = torch.are_deterministic_algorithms_enabled()
        rng = torch.get_rng_state()
        with deterministic_train(device):
            for d in (1., 100.):
                metrics = measure(model, job, state, batch, d)
                assert metrics == measure(model, job, state, batch, d)
                assert all(torch.equal(state[k], v) for k, v in model.state_dict().items())
                assert metrics["sigma"]*d == pytest.approx(metrics["raw"], abs=1e-5)
                assert metrics["weight_c"] == pytest.approx(metrics["D_c"], abs=1e-12)
                assert 0 <= metrics["nonzero"] <= metrics["coverage"] <= 1
                if kind == "s" and f == "gcn":
                    assert "head.3.silent" in metrics and "head.1.current_sd" in metrics
            _, curve = warm(model, job.config(), data, torch.arange(12).reshape(2, 6),
                            device, 100., True)
            assert len(curve) == 2 and model.training
            model.eval()
            with pytest.raises(ValueError):
                measure(model, job, state, batch, 1.)
        assert torch.equal(rng, torch.get_rng_state())
        assert old == torch.are_deterministic_algorithms_enabled()
    assert initial[0] == initial[1]


@pytest.mark.parametrize("d", [.00390625, .5, 1., 16., 100.])
def test_adam_coordinates(d):
    original = nn.Sequential(nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, 3)).double()
    effective = nn.Sequential(nn.Linear(5, 4), nn.Tanh(), nn.Linear(4, 3)).double()
    effective.load_state_dict(original.state_dict())
    with torch.no_grad():
        for p in effective[2].parameters():
            p.div_(d)
    a = torch.optim.Adam(original.parameters(), lr=.004)
    b = torch.optim.Adam([dict(params=effective[0].parameters()),
                          dict(params=effective[2].parameters(), lr=.004/d, eps=d*1e-8)], lr=.004)
    for i in range(6):
        x = torch.randn(7, 5, dtype=torch.float64)
        y = torch.randn(7, 3, dtype=torch.float64)
        for opt, pred in ((a, original(x)/d), (b, effective(x))):
            opt.zero_grad()
            ((pred-y).square().mean()*(1e-8 if i == 0 else 1)).backward()
            opt.step()
        for k in (0, 2):
            for u, v in zip(original[k].parameters(), effective[k].parameters(), strict=True):
                torch.testing.assert_close(u/(d if k else 1.), v, atol=1e-11, rtol=1e-10)


def metric(x):
    return dict(sigma_c=x, sigma=x, D=x, D_c=x, coverage=.5, nonzero=.0001)


def fake_stats():
    stats = {}
    for t in AT:
        stats["gin", t, 100.] = metric(1.)
        stats.update({("gcn", t, d): metric(2./d) for d in GRID})
    return stats


def test_decision():
    stats = fake_stats()
    assert decide(stats)["proposed_divisors"] == [2.]
    assert choose(1., {d: 1. for d in GRID}) == 1.
    assert choose(0., {d: 1. for d in GRID}) is None
    assert not degenerate(metric(1.))
    for k, v in (("coverage", .499), ("nonzero", .00009), ("sigma_c", 1e-7), ("D_c", 0.)):
        assert degenerate(dict(metric(1.), **{k: v}))
    for t in AT:
        assert decide(stats)["stage"] == t
        stats["gcn", t, 1.]["coverage"] = .01
    assert decide(stats)["stop"] == ["all_degenerate"]
    stats = fake_stats()
    stats["gin", 0, 100.]["sigma"] = .25
    assert decide(stats)["stop"] == ["sensitive_sigma"] and decide(stats)["stage"] == 0
    stats["gin", 0, 100.]["sigma"] = .5
    assert not decide(stats)["stop"]
    stats["gin", 0, 100.]["sigma"] = .125
    assert "endpoint_sigma" in decide(stats)["stop"]
    with pytest.raises(ValueError):
        choose(float("inf"), {d: 1. for d in GRID})


def test_stats_and_invalid():
    fields = {}
    variations(fields, "x", torch.tensor([[10., 2.], [10., 2.]]))
    assert fields["x"] == 4 and fields["x_c"] == 0
    with pytest.raises(ValueError):
        finite({"nan": torch.tensor(float("nan"))})
    job = Probe("gin", "a", 1001)
    assert divisors(job) == (1.,)
    records = dict(rows=[dict(stage=0, d=1., batch=b, fields=metric(float(b)))
                         for b in range(129, 137)], warm={})
    assert means(job, records)[0, 1.]["sigma"] == 132.5
    records["rows"].append(records["rows"][0])
    with pytest.raises(ValueError):
        means(job, records)
    data = {(f, "s", t, d): {s: dict(m, coverage=(0. if s == 1001 else .5)) for s in SEEDS}
            for (f, t, d), m in fake_stats().items()}
    result = aggregate(data)
    assert result["decision"]["stage"] == 0
    assert all(r["degenerate_seeds"] == [1001] for r in result["measurements"]
               if "degenerate_seeds" in r)
