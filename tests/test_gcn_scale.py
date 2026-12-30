"""04m 在服务器用合成图测试所有新配方、训练入口和六项校正。"""
from dataclasses import replace
import sys

import numpy as np
import pytest
import torch
from conftest import ROOT
from torch import nn

sys.path.insert(0, str(ROOT/"scripts"))
import gcn_scale as g
import gcn_scale_audit as audit
import gcn_scale_budget as costs
import gcn_scale_stats as stats
import gin_dose_train as train
from batch_packed import synthetic
from direct_export import read
from gcn_scale_probe import NAMES, measure
from gin_dose import CONFIRM, Dose, build as original, for_card
from gin_dose_data import Packed
from gin_inputs import packed
from gin_learn import optimizer, parameters
from gin_mechanism import BranchDropout, Static
from gin_noise_sources import lf
from gnn2snn.direct_train.network import Steps
from gnn2snn.teachers.state import seed_all


def make(tag, seed=911):
    seed_all(seed)
    job = g.Scale(g.ARMS[tag], seed)
    return job, g.build(job, job.config())


def tiny(n):
    return Packed(torch.randn(n*2, 5), torch.tensor([[0, 1], [1, 0]]).repeat(1, n),
                  torch.arange(n) % 10, torch.arange(n+1)*2, torch.arange(n+1)*2)


def test_reference_and_initial():
    assert lf(g.PLAN) == g.PLAN_SHA
    assert audit.legacy()["seal"] == g.SEAL
    init = g.check_initial()
    audit.check_previous(init, {})
    assert len(init) == 8
    assert all({v for k, v in d.items() if k != "ai20"} == {d["common"]}
               and d["ai20"] != d["common"] for d in init.values())
    with pytest.raises(ValueError):
        g.Scale(g.ARMS["st0"], 901)
    with pytest.raises(ValueError):
        g.Scale(replace(g.ARMS["st0"], output_divisor=10), 911)
    with pytest.raises(ValueError):
        audit.check_previous(init, {(911, 0): "changed"})


@pytest.mark.parametrize("tag", list(g.ARMS))
def test_intervention(tag):
    job, model = make(tag)
    p = 0 if tag in ("st0", "qt0") else 10 if tag == "st10" else 20
    decay = {"at20": 1e-6, "ai20": 1e-4}.get(tag, 0.)
    opt, _ = optimizer(model, job.config())
    assert opt.param_groups[0]["weight_decay"] == decay
    assert opt.param_groups[0]["lr"] == .004 and job.percent == p
    assert len(g.activations(model)) == 6
    expected = Steps if tag.startswith("s") else Static if tag == "qt0" else nn.ReLU
    assert all(type(m) is expected for m in g.activations(model))
    assert len([m for m in model.modules() if isinstance(m, BranchDropout)]) == (4 if p else 0)
    if p:
        for block in model.blocks:
            mask = block.relu[1](torch.ones(8, 64, 146))
            assert torch.equal(mask[0].expand_as(mask), mask)
            assert (mask == 0).any() and (mask > 1).any()
    ref = Dose("gcn", "s" if job.steps else "a", 4, 0 if job.steps else 1, p, 911)
    seed_all(911)
    base = original(ref, ref.config())
    for k, v in base.named_parameters():
        div = 100 if tag == "ai20" and k in {"head.4.weight", "head.4.bias"} else 1
        assert torch.equal(dict(model.named_parameters())[k], v/div)
    if tag == "qt0":
        for k, mod in list(base.named_modules()):
            if type(mod) is nn.ReLU:
                base.set_submodule(k, Static("grid", 4.))
    if tag == "ai20":
        with torch.no_grad():
            base.head[4].weight.div_(100)
            base.head[4].bias.div_(100)
    batch = packed(synthetic(7, 122))(list(range(7)))
    for training in (True, False):
        seed_all(929)
        y = model.train(training)(batch)
        seed_all(929)
        y0 = base.train(training)(batch)
        expected = y0 if tag == "ai20" else y0/100
        assert torch.equal(y, expected) and y.shape == (7, 10)
        if training:
            y.square().mean().backward()
            expected.square().mean().backward()
            for param, other in zip(model.parameters(), base.parameters(), strict=True):
                assert param.grad is not None and torch.isfinite(param.grad).all()
                torch.testing.assert_close(param.grad, other.grad)
        else:
            assert torch.equal(y, model(batch))
    assert parameters(model) == parameters(base)


@pytest.mark.parametrize("tag", ("st0", "st20", "ai20", "qt0"))
def test_probe(tag):
    job, model = make(tag)
    public, private = measure(job, model, tiny(512), torch.device("cpu"))
    assert tuple(public["layers"]) == NAMES and "bias" not in public and len(private["bias"]) == 10
    assert public["layers"]["head.1"]["total"] == 512*73
    assert public["layers"]["block1"]["total"] == 1024*146
    assert (public["upper"] is None) == (tag == "ai20")
    assert public["effective_sd"] == pytest.approx(public["raw_sd"]/job.recipe.output_divisor)


def test_lanes_and_budget():
    assert len(g.jobs()) == len(set(g.jobs())) == 56
    prior = [{"s": 26., "a": 3.8}, {"s": 27., "a": 3.7}]
    cards = []
    for card in (0, 1):
        groups = g.waves(card)
        assert [j for batch in groups for j in batch] == for_card(g.jobs(), card)
        assert all(len({j.seed for j in lane}) == 1 and len(lane) == 7 for lane in zip(*groups))
        cards.append([dict(card=card, side=costs.side(group[0]), lanes=4, keys=[j.key for j in group],
                           train_seconds=.5, val_seconds=.1, peak=256) for group in groups])
    b = costs.estimate(prior, cards)
    assert b["feasible"] and b["wall"] == pytest.approx((27*3+3.8*4)*240/3600+.75)
    cards[1][2]["train_seconds"] = 18.
    assert not costs.estimate(prior, cards)["feasible"]
    cards[1][2]["peak"] = 64*2**30
    with pytest.raises(ValueError):
        costs.estimate(prior, cards)
    cards[1][2]["peak"] = 1
    cards[0][4]["keys"].reverse()
    with pytest.raises(ValueError):
        costs.estimate(prior, cards)


def test_conjunction_guard_and_six_tests():
    values, hits = {}, {}
    for tag in (*g.PRIOR, *g.ARMS):
        hits[tag] = np.zeros((8, 5000), dtype=np.uint8)
        count = {"st0": 3350, "st10": 3050, "st20": 3200, "ai20": 3200}.get(tag, 3000)
        hits[tag][:, :count] = 1
        values[tag] = dict(h=hits[tag].sum(1, dtype=np.int64), t=np.full(8, 30000), v=np.full(8, 3000))
    assert stats.TAILS == {"nominal": .025, "adjusted": .025/6}
    result = stats.calculate(values, hits, draws=256)
    assert result["gates"]["st0"]["all_four"] and result["zero_beats_both"]
    assert not result["gates"]["st20"]["all_four"] and result["gates"]["st20"]["second_open"]
    assert not result["gates"]["st10"]["second_open"]
    assert result["tests"][4]["raw"] == "左侧领先" and result["tests"][4]["verdict"] == "未定"
    assert [x["seed"] for x in result["tests"]] == list(range(44001, 44019))
    assert ["adjusted" in x["crossed"] for x in result["tests"]] == [True]*15+[False]*3
    values["at20"]["t"] -= 2000
    values["at20"]["v"] -= 50
    result = stats.calculate(values, hits, draws=128)
    assert result["impaired"] == {"at20": ["v"]} and not result["gates"]["st0"]["all_four"]
    values["at20"]["v"] += 50
    values["at20"]["h"] -= 48
    assert stats.flags(values, 0) == {} and stats.flags(values, 1) == {"at20": ["h"]}
    with pytest.raises(ValueError):
        stats.calculate(values, hits, draws=10)


def test_train_reload_one_open(tmp_path, monkeypatch):
    cpu = torch.device("cpu")
    job, _ = make("st10")
    tv = packed(synthetic(20, 68)), tiny(5000)
    reg = dict(commit="2"*40, data=dict(seed=41027), versions=train.versions())
    monkeypatch.setattr(train, "should_stop", lambda *args: True)
    train.learn(job, tmp_path, reg, cpu, 0, tv, builder=g.build)
    row = read(tmp_path/"training"/(job.key+".json"))
    monkeypatch.setattr(train, "read_row", lambda *args: row)
    train.replay(tmp_path, job, reg, cpu, 0, tv, builder=g.build)
    train.holdout(tmp_path, job, reg, cpu, 0, tiny(50), "5"*64, builder=g.build)
    with pytest.raises(FileExistsError):
        train.holdout(tmp_path, job, reg, cpu, 0, tiny(50), "5"*64, builder=g.build)
