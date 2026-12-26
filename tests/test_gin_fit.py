"""04k 只用合成数据。局部导数、同初值、分道、时间门、训练/重载和检验边界。"""
from dataclasses import replace
import sys

import numpy as np
import pytest
import torch
from conftest import ROOT
from spikingjelly.activation_based import neuron, surrogate

sys.path.insert(0, str(ROOT/"scripts"))
import gin_dose as d
import gin_dose_train as train
import gin_fit as f
import gin_fit_audit as audit
import gin_fit_budget as costs
import gin_fit_stats as stats
from batch_packed import synthetic
from direct_export import read
from gin_dose_data import Packed
from gin_inputs import packed
from gin_learn import optimizer, parameters
from gin_mechanism import BranchDropout, Static
from gnn2snn.direct_train.network import Steps
from gnn2snn.teachers.state import seed_all
from run_gin_fit import paired_lanes


def spikes(current, alpha, theta=4.):
    node = neuron.IFNode(v_threshold=theta, v_reset=None, step_mode="m",
                         surrogate_function=surrogate.ATan(alpha=alpha))
    return node(current)


@pytest.mark.parametrize("alpha", (2., .5))
def test_derivative(alpha):
    # 直接对真实的 SpikingJelly 求导，再与不依赖框架的乘积式核对。
    x = torch.linspace(-2., 6., 4001, dtype=torch.float64, requires_grad=True)
    y = spikes(x.expand(8, -1), alpha)
    assert torch.equal(y, spikes(x.expand(8, -1), 2.))
    g = torch.autograd.grad(y.mean(0).sum(), x)[0]
    if alpha == .5:
        assert .01004 < g.min() < .01005 and g.max() == pytest.approx(.25)
        assert (g >= 0).all()
    else:
        assert g.min() == pytest.approx(-153.5) and int((g.abs() > 1).sum()) == 44
    generator = torch.Generator().manual_seed(41021)
    z = torch.randn(8, 67, generator=generator, dtype=torch.float64).mul_(3.).requires_grad_()
    s = spikes(z, alpha)
    observed = torch.autograd.grad(s.mean(0).sum(), z)[0]
    before = z.detach().cumsum(0)-4*(s.detach().cumsum(0)-s.detach())
    local = (alpha/2)/(1+(torch.pi*alpha*(before-4)/2)**2)
    reference = (1-(1-4*local).flip(0).cumprod(0).flip(0))/32
    torch.testing.assert_close(observed, reference, rtol=1e-11, atol=1e-12)
    if alpha == .5:
        assert torch.all((observed >= 0) & (observed <= 1/32))
        equiv = spikes(z/4, 2., 1.)
        assert torch.equal(equiv, s)
        torch.testing.assert_close(torch.autograd.grad(equiv.mean(0).sum(), z)[0], observed,
                                   atol=1e-12, rtol=1e-11)


def make(tag, seed=911):
    job = f.Fit(f.ARMS[tag], seed)
    seed_all(seed)
    return job, f.build(job, job.config())


def test_six_configurations():
    initial = f.check_initial()
    assert len(initial) == 8
    assert all({v for k, v in entry.items() if k != "ai30"} == {entry["common"]}
               and entry["ai30"] != entry["common"] for entry in initial.values())
    assert len(f.jobs()) == len(set(f.jobs())) == 48
    with pytest.raises(ValueError):
        f.Fit(f.NEW_ARMS[0], 901)
    with pytest.raises(ValueError):
        f.Fit(replace(f.ARMS["gt20"], alpha=.6), 911)
    with pytest.raises(ValueError):
        audit.validate_choice(dict(include_temp=False, doses={"gin-a": 30, "gin-s": 20}))
    with pytest.raises(ValueError):
        audit.validate_choice(dict(include_temp=True, doses={"gin-a": 30, "gin-s": 10}))


@pytest.mark.parametrize("tag", list(f.ARMS))
def test_actual_interventions(tag):
    j, model = make(tag)
    recipe = j.recipe
    p = 30 if tag in {"at30", "ai30", "ct30"} else 20
    family = "a" if p == 30 else "grid" if tag == "qt20" else "s"
    cfg = j.config()
    expected_lr, l2 = {"at30": (.002, 1e-6), "ai30": (.002, .0001)}.get(tag, (.004, 0.))
    assert (cfg.lr, cfg.weight_decay) == (expected_lr, l2)
    assert recipe.kind == family and cfg.batch_size == 128 and cfg.model == "gin"
    opt, _ = optimizer(model, cfg)
    assert all((g["lr"], g["weight_decay"]) == (expected_lr, l2) for g in opt.param_groups)
    raw = d.Dose("gin", family, 4, 0, p, 911)
    seed_all(911)
    base = d.build(raw, raw.config())
    w = dict(base.named_parameters())
    for k, v in model.named_parameters():
        assert torch.equal(v, w[k]/100 if tag == "ai30" and k.startswith("heads.") else w[k])
    assert len([u for u in model.modules() if isinstance(u, Static)]) == (8 if tag == "qt20" else 0)
    for block in model.blocks:
        assert isinstance(block.mlp[-1], BranchDropout) and block.mlp[-1].p == p/100
    neurons = [u.node for u in model.modules() if isinstance(u, Steps)]
    assert len(neurons) == (8 if tag in {"st20", "gt20"} else 0)
    assert all(n.surrogate_function.alpha == (.5 if tag == "gt20" else 2.)
               and n.v_reset is None and not n.detach_reset and n.v_threshold == 4. for n in neurons)
    samples = packed(synthetic(16, 771))
    batch = samples(list(range(16)))
    if tag == "ai30":
        with torch.no_grad():
            for param in base.heads.parameters():
                param.div_(100)
    for mode in (True, False):
        seed_all(602)
        y = model.train(mode)(batch)
        seed_all(602)
        expected = base.train(mode)(batch)
        assert torch.equal(y, expected if tag == "ai30" else expected / 100)
        y.square().mean().backward()
        assert all(t.grad is not None and torch.isfinite(t.grad).all() for t in model.parameters())
        model.zero_grad(set_to_none=True)


def test_gradient_effect_only():
    batch = packed(synthetic(16, 772))(list(range(16)))
    grads = []
    for tag in ("st20", "gt20"):
        _, model = make(tag)
        seed_all(720)
        logits = model(batch)
        logits.square().mean().backward()
        grads.append((logits.detach(), model.blocks[0].mlp[0].weight.grad,
                      model.heads[-1].weight.grad, parameters(model)))
    assert torch.equal(grads[0][0], grads[1][0]) and grads[0][3] == grads[1][3]
    assert not torch.equal(grads[0][1], grads[1][1])
    assert torch.equal(grads[0][2], grads[1][2])


def test_pairing_and_deadline():
    old = {"0": {"a": 7., "s": 24.}, "1": {"a": 8., "s": 23.}}
    observations = []
    for card in (0, 1):
        lanes = list(paired_lanes(card))
        assert list(map(len, lanes)) == [8, 4]
        scheduled = [j for wave in lanes for lane in wave for j in lane]
        assert len(scheduled) == len(set(scheduled)) == 24
        assert set(scheduled) == set(d.for_card(f.jobs(), card))
        observations.append([dict(side=s, lanes=len(batch), keys=[j.key for j in batch],
             train_seconds=1., val_seconds=.1, peak=1024) for s, batch in costs.plans(card)])
    b = costs.estimate(old, observations)
    assert b["wall"] == pytest.approx((8+24)*2*224/3600+.75)
    assert costs.enough(b, b["latest_start_ns"]) and not costs.enough(b, b["latest_start_ns"]+1)
    observations[1][3]["train_seconds"] = 10
    revised = costs.estimate(old, observations)
    assert revised["latest_start_ns"] < b["latest_start_ns"]
    observations[1][3]["keys"][0] = "extra"
    with pytest.raises(ValueError):
        costs.estimate(old, observations)


def test_guarded_logic():
    groups = {k: [k+str(i) for i in range(8)] for k in (*f.PRIOR, *f.ARMS)}
    hits = {k: np.zeros((8, 5000), dtype=np.uint8) for k in groups}
    values = {}
    for k, matrix in hits.items():
        count = {"st0": 3050, "st20": 3200, "gt20": 3400, "ai30": 3200}.get(k, 3000)
        matrix[:, :count] = 1
        values[k] = dict(h=matrix.sum(1, dtype=np.int64), t=np.full(8, 30000), v=np.full(8, 3000))
    result = stats.calculate(groups, values, hits, draws=256)
    first = result["tests"][0]
    assert first["seed"] == 41004 and first["raw"] == "左侧领先" and first["verdict"] == "未定"
    assert [r["seed"] for r in result["tests"][1:]] == list(range(42002, 42019))
    assert not result["gates"]["st0"]["second_open"]
    assert result["gates"]["st20"]["second_open"] and not result["gates"]["st20"]["all_four"]
    assert result["gates"]["gt20"]["all_four"]
    values["at30"]["t"] -= 2000
    values["at30"]["v"] -= 50
    result = stats.calculate(groups, values, hits, draws=64)
    assert result["impaired"] == {"at30": ["V"]}
    assert result["gates"]["gt20"]["second_open"] and not result["gates"]["gt20"]["all_four"]
    values["at30"]["v"] += 50
    values["at30"]["h"] -= 48
    assert not stats.impaired(values, 0) and stats.impaired(values, 1) == {"at30": ["H"]}


def test_injected_model_and_once(tmp_path, monkeypatch):
    calls = []

    def builder(job, cfg):
        calls.append(job.key)
        return f.build(job, cfg)

    cpu = torch.device("cpu")
    val = Packed(torch.randn(10000, 5), torch.tensor([[0, 1], [1, 0]]).repeat(1, 5000),
                 torch.arange(5000) % 10, torch.arange(5001)*2, torch.arange(5001)*2)
    tv = packed(synthetic(20, 68)), val
    job = f.Fit(f.ARMS["gt20"], 911)
    reg = dict(commit="2"*40, data=dict(seed=41027), versions=train.versions())
    monkeypatch.setattr(train, "should_stop", lambda *args: True)
    train.learn(job, tmp_path, reg, cpu, 0, tv, builder=builder)
    row = read(tmp_path/"training"/(job.key+".json"))
    monkeypatch.setattr(train, "read_row", lambda *args: row)
    train.replay(tmp_path, job, reg, cpu, 0, tv, builder=builder)
    hold = packed(synthetic(20, 69))
    train.holdout(tmp_path, job, reg, cpu, 0, hold, "5"*64, builder=builder)
    assert calls == [job.key]*3
    with pytest.raises(FileExistsError):
        train.holdout(tmp_path, job, reg, cpu, 0, hold, "5"*64, builder=builder)
