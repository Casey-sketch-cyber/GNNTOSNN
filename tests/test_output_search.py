"""固定的搜索预算、轨迹、候选平移、解码与能力边界。"""
from copy import deepcopy

import pytest
import torch

from conftest import make_model, small_batch
from gnn2snn.convert.output_metrics import PAIRS, TERMS, check_split, decompose, evaluate
from gnn2snn.convert.output_search import (ALPHAS, ARMS, BUDGET, CODES, METRICS, ORDER, SITES,
                                           TARGET, ZERO, check_choice, coordinate, grid, losses,
                                           materialize, observed, replay)
from gnn2snn.convert.receiver_timing import fire


@pytest.mark.parametrize("arm", list(TARGET))
def test_trajectory_budget_and_incumbent(arm):
    calls = []

    def score(choice):
        calls.append(choice)
        return dict.fromkeys(METRICS, .5), len(calls)

    plan, trace = coordinate(arm, score)
    assert plan == dict(choice=ZERO, offset=1)
    expected = [ZERO]
    sites = [i for i in [0, 1, 2, 3, 4, 5, 6, 7, 6, 5, 4, 3, 2, 1, 0]
             if i or arm != "V"]
    for j in sites:
        for level in (range(1) if arm == "V" else range(7)):
            for tick in ([0] if not j or arm.endswith("a") else [0, -2, 2, -4, 4]):
                if level or tick:
                    expected.append(ZERO[:j]+((level, tick),)+ZERO[j+1:])
    assert calls == expected
    assert len(calls) == (91 if arm.endswith("a") else 53 if arm == "V" else 455)
    assert sum(BUDGET.values())*24 == 40584
    assert replay(arm, trace) == ZERO
    assert trace["moves"] == [[j, 0, 0] for j in sites]
    assert ORDER.count(7) == 1
    trace["costs"].pop()
    with pytest.raises(ValueError):
        replay(arm, trace)


def test_new_ties_and_strict_improvement():
    # 第一处初始失分 1.0，其他六档同为相邻更小的双精度数。
    lower = float.fromhex("0x1.fffffffffffffp-1")
    def score(setting):
        return dict(cE=lower if setting[0][0] else 1., H=.1, E=.2), setting
    plan, trace = coordinate("S", score)
    assert plan["offset"] == replay("S", trace) == ((1, 0),)+ZERO[1:]
    assert coordinate("E", score)[0]["choice"] == coordinate("H", score)[0]["choice"] == ZERO
    for key, value in (("moves", [[1, 0, 0]]), ("scores", dict(E=0, cE=1., H=0))):
        with pytest.raises(ValueError):
            replay("S", dict(trace, **{key: value}))
    trace["costs"][3] = float("nan")
    with pytest.raises(ValueError):
        replay("S", trace)


def test_absolute_grid_floor_and_rules():
    assert ALPHAS == (1., .75, 4/3, .5, 2., .25, 4.)
    assert CODES == (0, -2, 2, -4, 4)
    assert len(grid("S", 0)) == 7 and len(grid("H", 1)) == 35
    base = {k: torch.tensor([.001, 3.], dtype=torch.double) for k in SITES}
    for i, alpha in enumerate(ALPHAS):
        choice = ((i, 0),) * 8
        t, _ = materialize(base, choice)
        assert t[SITES[0]].tolist() == [max(.001, alpha*.001), 3.*alpha]
    for name, site, pair in [("S", 0, (1, 2)), ("E", 1, (1, 6)), ("Ha", 1, (3, 2)),
                             ("V", 2, (3, 0)), ("A", 3, (1, 0)), ("H", 4, (True, 0))]:
        with pytest.raises(ValueError):
            check_choice(name, ZERO[:site]+(pair,)+ZERO[site+1:])


@pytest.mark.parametrize("dtype", [torch.float, torch.double])
def test_constant_current_and_error_decomposition(dtype):
    theta = torch.ones(6, dtype=dtype)
    x = torch.tensor([[-1, 0, 1/8, 1/4, 1, 2]], dtype=dtype)
    for code in CODES:
        spikes, _ = fire([x]*4, theta, torch.tensor(code))
        entry = dict(events=spikes, currents=[x]*4)
        n = observed({"layer": entry})["layer"]
        assert n.tolist() == [[0, 0, 1, 1, 4, 4]]
        split = decompose(entry, theta)
        assert split["clip2"] == 1 and split["timing2"] == 0 and split["round2"] == 1/64
    xs = [x*0]*3+[x*8]
    spikes, _ = fire(xs, theta, torch.tensor(0))
    split = decompose(dict(events=spikes, currents=xs), theta)
    assert split["clip_timing"] > 0 and sum(split[k] for k in TERMS) == split["total2"]
    with pytest.raises(ValueError):
        check_split(dict(split, timing2=0))


def test_centering_and_equal_weight_H():
    y = torch.tensor([[3., 4.], [0., 1.]])
    z = y+torch.tensor([[2.], [-2.]])
    hidden = {k: torch.ones(3, 1, dtype=torch.double)*(i+1) for i, k in enumerate(SITES)}
    counts = {k: torch.full((3, 1), 4 if i else 0) for i, k in enumerate(SITES)}
    t = {k: v[0] for k, v in hidden.items()}
    scores = losses(z, y, counts, t, hidden)
    assert scores == dict(E=16/26, cE=0., H=1/8)
    with pytest.raises(ValueError):
        losses(z, torch.ones_like(y), counts, t, hidden)


def test_measure_and_frozen_legacy():
    model, b = make_model("cifar10-sp", "gin").eval(), small_batch("cifar10-sp", torch.float)
    base = {k: torch.ones(model.cfg.width) for k in SITES}
    plans = {a: dict(choice=ZERO, offset=torch.zeros(10)) for a in ARMS}
    b.y = torch.arange(b.num_graphs)
    result, paired = evaluate(model, [(None, b)], base, plans, old_offset=torch.zeros(10))
    assert result["legacy_offset"] == result["arms"]["S"]["score"]
    assert paired.shape == (b.num_graphs, len(PAIRS)) and not paired.any()
    vals = result["arms"]["H"]
    assert vals["H"] == sum(v["error"] for v in vals["layers"].values())/8
    m = dict(codes=materialize(base, ZERO)[1], offset=torch.ones(10))
    original = deepcopy(m)
    later, _ = evaluate(model, [(None, b)], base, plans, historical=m)
    assert later["legacy_offset"] is None and "M" in later["arms"]
    assert torch.equal(m["offset"], original["offset"])
    with pytest.raises(ValueError):
        evaluate(model, [(None, b)], base, plans, old_offset=torch.zeros(10), historical=m)
