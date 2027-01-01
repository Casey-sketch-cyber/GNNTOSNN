"""04o 原服务器上的合成测试。真实图、预检 GPU 和 W 均不在本文件调用。"""
import sys
from pathlib import Path

import pytest
import torch
from conftest import ROOT
from torch_geometric.nn import global_mean_pool

sys.path.insert(0, str(ROOT/"scripts"))

import readout_train as training
import run_readout_train as run
from batch_packed import synthetic
from gin_dose import build as classic
from gin_inputs import packed
from gin_learn import folders, parameters
from gin_mechanism import BranchDropout
from gin_noise_sources import lf
from gnn2snn.teachers.state import seed_all
from if_scale_guard import any_pause
from readout_budget import MEMORY, estimate
from readout_data import SPLIT, indices, sealed, sources
from readout_model import (MAIN, PLANS, SEARCH, TAGS, Run, build, choose, confirm, grid, initial,
                           panel, profiles, screen, waves)


def test_design():
    assert all(lf(Path(n)) == sha for n, sha in PLANS.items())
    assert [x["count"] for x in sources()] == [35000, 5000]
    jobs = screen()
    assert len(jobs) == len(set(jobs)) == 72
    assert [len(grid(k)) for k in SEARCH] == [6, 6, 6, 9, 9]
    counts = {j.key: 1600 for j in jobs}
    small = choose(counts)
    assert small == {k: [0, 0] for k in SEARCH}
    assert len(confirm(small, False)) == 64
    assert len(confirm(small, True)) == 96
    for j in jobs:
        counts[j.key] += (j.percent > 0)*20 + (j.l2 > 0)*10
    large = choose(counts)
    assert large == {k: [10, 1] for k in SEARCH}
    with pytest.raises(ValueError):
        choose({**counts, "W": 0})
    with pytest.raises(ValueError):
        choose({**counts, jobs[0].key: 1.1})
    for ext in (False, True):
        study = panel(large, ext)
        assert all(len(g) == (16 if ext and k in MAIN else 8) for k, g in study.items())
        group = confirm(large, ext)
        assert len(group) == len(set(group)) == (144 if ext else 104)
        assert {j.seed for j in group}.isdisjoint(j.seed for j in screen())
        for card in (0, 1):
            for wave in waves(group, card):
                assert all((j.seed-1) % 2 == card and j.tag == wave[0].tag for j in wave)
            assert len(waves(jobs, card)) == 9
    for args in (("IL", 10, 3, 1111), ("IO", 0, 0, 1101), ("ZL", 0, 0, 1119)):
        with pytest.raises(ValueError):
            Run(*args)


def test_initials_and_budget():
    assert len(initial(screen())) == 72
    assert len(initial(confirm({k: [20, 1] for k in SEARCH}, True))) == 144
    def make(u):
        return [{"measured": [dict(keys=[j.key for j in g], lanes=4, card=c,
                                   side="s" if g[0].steps else "a",
                                   train_seconds=u+c*.1, val_seconds=.8, peak=1024)
                              for g in profiles(c)]} for c in range(2)]
    assert estimate(make(2.))["extra"]
    b = estimate(make(4.))
    assert b["feasible"] and not b["extra"]
    assert b["base_hours"] == pytest.approx(1.5+22*240*(235*4.1/96+1)/3600)
    assert b["full_hours"] == pytest.approx(1.5+27*240*(235*4.1/96+1)/3600)
    assert not estimate(make(7.))["feasible"]
    m = make(2.)
    m[1]["measured"][0]["peak"] = MEMORY
    assert not estimate(m)["feasible"]
    m[0]["measured"][2]["keys"] = ["wrong"]
    with pytest.raises(ValueError):
        estimate(m)


@pytest.mark.parametrize("tag", TAGS)
def test_reference_and_gradient(tag):
    j = Run(tag, 0, 0, 1111)
    data = packed(synthetic(6, 123))(list(range(6)))
    seed_all(j.seed)
    model = build(j, j.config()).eval()
    seed_all(j.seed)
    orig = classic(j, j.config()).eval()
    result = model(data)
    assert result.shape == (6, 10) and torch.equal(result, model(data))
    if tag.endswith("O"):
        assert torch.equal(result, orig(data))
    else:
        x = x0 = orig.embed(data.x)
        rates = []
        for block in orig.blocks:
            nxt = block(x, data.edge_index)
            b = global_mean_pool(nxt-x, data.batch, 6)
            rates.append(b.mean(0) if j.steps else b)
            x = nxt
        u = sum(rates)
        if tag != "ID":
            u = u+global_mean_pool(x0, data.batch, 6)
        torch.testing.assert_close(result, model.head(u), atol=1.e-5, rtol=1.e-5)
    model.train()
    model(data).square().sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.embed.weight.grad.abs().max() > 0


def test_dropout_and_split():
    drop = BranchDropout(.2)
    spikes = torch.ones(8, 130, 146)
    val = drop(spikes)
    assert (val == val[0]).all() and 0 < (val == 0).sum() < val.numel()
    assert torch.equal(drop.eval()(spikes), spikes)
    y = torch.arange(10).repeat(22)
    r, w = indices(y, 3)
    assert torch.equal(y[w].bincount(), torch.full((10,), 3))
    assert torch.equal(torch.cat((r, w)).sort().values, torch.arange(len(y)))
    assert torch.equal(indices(y, 3)[0], r)
    assert not torch.equal(indices(y, 3, SPLIT+1)[0], r)


def test_sealed_and_pause(tmp_path):
    root = tmp_path/"fit"
    root.mkdir()
    d = tmp_path/"data"
    d.mkdir(mode=0o700)
    w = d/"W.pt"
    w.touch()
    with pytest.raises(ValueError):
        sealed(root)
    w.chmod(0)
    assert sealed(root) == w
    (root/"release.json").touch()
    with pytest.raises(ValueError):
        sealed(root)
    j = Run("IL", 20, 1, 1101)
    data = packed(synthetic(12, 550))
    reg = dict(commit="a"*40, initial=initial([j]), data=dict(seed=SPLIT))
    (root/"pause0").touch()
    assert not training.learn(j, root, reg, torch.device("cpu"), 0, (data, data))
    folder, out = folders(root, j)
    state = torch.load(folder/"last.pt", map_location="cpu", weights_only=True)
    assert not out.exists() and not state["done"] and len(state["history"]) == 1
    assert state["optimizer"]["param_groups"][0]["weight_decay"] == 1.e-4
    assert any_pause(root)
    with pytest.raises(FileExistsError):
        training.learn(j, root, reg, torch.device("cpu"), 0, (data, data))
    assert not hasattr(run, "holdout")
