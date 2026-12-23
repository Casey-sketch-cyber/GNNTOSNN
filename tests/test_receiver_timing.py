"""固定案例与独立 CPU 参数实现。全用合成图。"""
from copy import deepcopy

import pytest
import torch

from conftest import ROOT, make_model, small_batch
from gnn2snn.convert.diagnosis import simulate as original
from gnn2snn.convert.receiver_metrics import evaluate, layer_totals, operations
from gnn2snn.convert.receiver_timing import (ARMS, CODES, SITES, calibrate, check_size, choose,
                                            cost, fire, simulate, target, validate_plan)


def hand(x1, x2):
    return list(torch.tensor([x1, x2], dtype=torch.double).T.unsqueeze(-1).unbind())


@pytest.mark.parametrize("value,winner", [(.55, 1), (.60, 2)])
def test_delay(value, winner):
    xs = hand((.55, 0, 0, 0), (value, -value, 0, 0))
    th = torch.ones(1, dtype=torch.double)
    for c, first, wrong, down in [(0, 1, True, 2), (1, 3, value == .60, 2), (2, 4, False, 1)]:
        events, _ = fire(xs, th, torch.tensor(c))
        assert [i for i, s in enumerate(events, 1) if s[0]] == [first]
        assert bool(sum(int(s[1]) for s in events)) is wrong
        assert sum(map(int, fire([2*s[0] for s in events], th, None)[0])) == down
    assert [int(choose(xs, th, a)) for a in "MRJ"] == [winner]*3


def test_prefix_advantage():
    xs = hand((1, 0, 0, 0), (.20, .10, .14, .16))
    th = torch.ones(1, dtype=torch.double)
    assert [int(choose(xs, th, a)) for a in "MRJ"] == [0, 0, -2]
    for code, tick, downstream in [(0, 4, 1), (-2, 3, 2)]:
        events, _ = fire(xs, th, torch.tensor(code))
        assert [i for i, s in enumerate(events, 1) if s[1]] == [tick]
        assert sum(map(int, fire([2*s[1] for s in events], th, None)[0])) == downstream
        q, _ = target(xs, th)
        assert int(cost(events, q, "J")) == 4*(7 if code == 0 else 5)
        assert int(cost(events, q, "M")) == 8


def test_ties_clip_quota_and_causality():
    th = torch.ones(5, dtype=torch.double)
    zero = torch.zeros(1, 5, dtype=torch.double)
    end = torch.tensor([[-.5, .5, 1.5, 3.5, 8.]], dtype=torch.double)
    q, _ = target([zero]*3+[end], th)
    assert q.tolist() == [[0, 1, 2, 4, 4]]
    for a in "MRJ":
        assert not choose([zero]*4, th, a).any()
    for c in CODES:
        first = torch.randn(7, 5, dtype=torch.double)
        xs = [first, first/2, -first, first]
        s = fire(xs, th, torch.tensor(c))[0]
        t = fire(xs[:3]+[first+42], th, torch.tensor(c))[0]
        assert all(torch.equal(left, right) for left, right in zip(s[:3], t[:3], strict=True))
    with pytest.raises(ValueError):
        target([zero]*3+[end*torch.nan], th)


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_constant_and_boundaries(dtype):
    th = torch.ones(11, dtype=dtype)
    x = (torch.arange(-1, 10, dtype=dtype)/8).view(1, -1)
    q, _ = target([x]*4, th)
    for c in CODES:
        events, v = fire([x]*4, th, torch.tensor(c))
        assert torch.equal(torch.stack(events).sum(0), q)
        entry = dict(events=events, voltage=v, currents=[x]*4)
        r = layer_totals(entry, th, x.relu(), torch.ones(1, dtype=torch.long), c == 0)
        assert r["max_abs"] == 0 and r["final_sse"] == 0 and r["boundary"] > 0
        with pytest.raises(ValueError):
            layer_totals(dict(entry, voltage=v+.1), th, x, torch.ones(1), False)


def test_integer_objectives():
    check_size(100_000)
    with pytest.raises(ValueError):
        check_size(100_000_000)
    q = torch.randint(5, (100, 13), dtype=torch.int16)
    events = [torch.rand(100, 13) > .55 for _ in range(4)]
    d = torch.stack(events).cumsum(0).double()-torch.arange(1, 5)[:, None, None]*q.double()/4
    for arm in "MRJ":
        v = cost(events, q, arm)
        terms = d.mean(1).square() if arm == "M" else d.square().mean(1)
        objective = terms[-1] if arm == "R" else terms[-1] + terms[:3].mean(0)
        div = {"M": 48*100**2, "J": 48*100, "R": 100}[arm]
        assert v.dtype == torch.int64
        torch.testing.assert_close(v.double()/div, objective, rtol=0, atol=1e-13)


@pytest.mark.parametrize("ds", ["mnist-sp", "cifar10-sp"])
def test_causal_gin_and_independent(ds, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    from receiver_reference import verify
    model, b = make_model(ds, "gin").eval().double(), small_batch(ds)
    state = deepcopy(model.state_dict())
    th = {k: torch.rand(model.cfg.width, dtype=torch.double)+.1 for k in SITES}
    plans, info = calibrate(model, b, th)
    assert [info["arms"][a]["candidates"] for a in ARMS] == [0, 49, 49, 49]
    raw = original(model, b, th, [4])[4]
    for arm in ARMS:
        replay, _ = simulate(model, b, th, arm, plans["A"]["codes"])
        assert torch.equal(replay, raw)
    _, diffs = verify(model, b, [b, b], th)
    assert max(v["output_max"] for v in diffs["arms"].values()) <= 1e-10
    assert not any(m._forward_hooks for m in model.modules())
    assert all(torch.equal(state[k], value) for k, value in model.state_dict().items())
    bad = deepcopy(plans["A"]["codes"])
    bad[SITES[0]][0] = 1
    with pytest.raises(ValueError):
        validate_plan("J", bad, th)
    b.y = torch.arange(b.num_graphs)
    with pytest.raises(ValueError):
        calibrate(model, b, th)
    with pytest.raises(ValueError):
        verify(model, b, [b], th)
    out, paired = evaluate(model, [(None, b), (None, b)], th, plans, plans["A"]["offset"])
    assert "y" in b and out["legacy_offset"] == out["arms"]["A"]["score"]
    for j, a in enumerate("AMR"):
        assert int(paired[:, j].sum()) == (out["arms"]["J"]["score"]["correct"]
                                          - out["arms"][a]["score"]["correct"])


def test_residual_ops():
    layers = {k: dict(events=i+1, outgoing=2*(i+1)) for i, k in enumerate(SITES)}
    ops = operations(layers, dict(nodes=10, graphs=2, edges=20, features=5, width=3, classes=2))
    assert ops["fixed_mac"] == 150 + 360 + 120 + 60
    assert ops["fixed_add"] == 240 + 30
    assert ops["common_add"] == 3*16 + 2*(8+12+12+8)
    assert ops["expanded"]["add"] == 270 + 128 + 3*3*(6+8+6)
    assert ops["transform_first"]["add"] == 270 + 128 + 3*(6+8+6) + 12*20*3
    assert ops["reset"] == 36 and ops["integrate"] == ops["compare"] == 960
