"""04j 仅合成输入。覆盖隔离、成本、分支、确定性、重载、选参和统计边界。"""
import sys

import numpy as np
import pytest
import torch
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))
import gin_dose as d
import gin_dose_budget as budget
import gin_dose_data as data
import gin_dose_stats as stats
import gin_dose_train as train
import gin_mechanism as old
from batch_packed import synthetic
from direct_export import read
from gin_inputs import packed
from gin_learn import check_checkpoint, folders, optimizer, parameters
from gin_mech_probe import unpack_bits
from gin_noise_sources import lf
from gin_study import validation_count
from gnn2snn.teachers.engine import epoch_pass
from gnn2snn.teachers.state import atomic_save, seed_all, sha256

CPU = torch.device("cpu")


def choose(base, percent, temp=True):
    jobs = d.base_jobs() + d.screen_jobs(base)
    counts = {j.key: 1000 + int(j.percent == percent)*50
              + int((j.lr_milli, j.l2_1e4) == base) for j in jobs}
    return d.selection(counts, temp)


def test_plan_selection():
    assert lf(d.PLAN) == d.PLAN_SHA
    jobs = d.base_jobs()+d.screen_jobs(d.BASES[0])
    assert len(jobs) == len({j.key for j in jobs}) == 58
    tied = {j.key: 3201 for j in jobs}
    assert d.choose_base(tied) == d.BASES[0]
    assert set(d.selection(tied, True)["doses"].values()) == {0}
    with pytest.raises(ValueError):
        d.selection(dict(tied, foreign=1), True)
    tied[jobs[0].key] = 5001
    with pytest.raises(ValueError):
        d.selection(tied, True)
    with pytest.raises(ValueError):
        d.Dose("gin", "s", 4, 0, 35, 911)
    with pytest.raises(ValueError):
        d.Dose("gcn", "grid", 4, 0, 20, 911)


@pytest.mark.parametrize("base", d.BASES)
def test_matrix(base):
    matrix = choose(base, 50)
    assert tuple(matrix["gcn"]) == base and set(matrix["doses"].values()) == {50}
    jobs = d.base_jobs()+d.screen_jobs(base)+d.confirm_jobs(matrix)
    assert len(jobs) == 154-(8 if base == d.COMMON else 0)
    assert len(jobs) == len(set(jobs)) == len({j.key for j in jobs})
    assert sum(bool(j.steps) for j in jobs) == 64
    cards = [set(d.for_card(jobs, n)) for n in (0, 1)]
    assert cards[0].isdisjoint(cards[1]) and cards[0] | cards[1] == set(jobs)
    assert len(cards[0]) == len(cards[1])
    shared = choose(base, 0, False)
    aliases = d.panel(shared)
    assert aliases["gin-S0"] == aliases["gin-Sp"] and "gin-temp" not in aliases
    assert len(d.confirm_jobs(shared)) == 56-(8 if base == d.COMMON else 0)


def test_partition_and_snapshot(tmp_path):
    y = torch.arange(45000).remainder(10)
    a, b = data.split_indices(y)
    assert [len(a), len(b)] == [40000, 5000]
    assert (y[b].bincount() == 500).all() and set(a.tolist()).isdisjoint(b.tolist())
    assert torch.equal(data.split_indices(y)[1], b)
    assert torch.all(a.diff() > 0) and torch.all(b.diff() > 0)
    with pytest.raises(ValueError):
        data.split_indices(y[:5000])
    ds = synthetic(51, 901)
    ids = torch.tensor([0, 1, 3, 9, 11, 12, 19, 23, 24, 49, 50])
    z = data.subset(packed(ds), ids)
    assert len(data.parity(ds, ids, z)) == 64
    path = tmp_path/"T.pt"
    atomic_save(vars(z), path)
    record = dict(count=len(ids), file=sha256(path), nodes=len(z.x), edges=z.edge.size(1))
    loaded = data.checked(path, record)
    assert torch.equal(loaded.x, z.x) and len(loaded.y) == len(ids)
    with pytest.raises(ValueError):
        data.checked(path, dict(record, file="wrong"))
    with pytest.raises(ValueError):
        data.unlock(tmp_path, {}, None, None)
    (tmp_path/"H.pt").touch()
    with pytest.raises(ValueError, match="禁止训练"):
        data.development(tmp_path, {})


@pytest.mark.parametrize("family,kind", [(f, k) for f in d.FAMILIES for k in ("a", "s")]
                         + [("gin", "grid"), ("gin", "temp")])
def test_branch_and_replay(family, kind):
    def make(p):
        seed_all(911)
        job = d.Dose(family, kind, *((2, 1) if kind == "a" else (4, 0)), p, 911)
        return job, d.build(job, job.config())

    job, model = make(0 if kind == "temp" else 30)
    _, plain = make(0)
    items = packed(synthetic(16, 23))
    batch = items(list(range(len(items))))
    assert parameters(model) == parameters(plain)
    drops = [m for m in model.modules() if isinstance(m, old.BranchDropout)]
    assert len(drops) == (0 if not job.percent else 4)
    if job.percent:
        for block in model.blocks:
            last = block.mlp[-1] if family == "gin" else block.relu[-1]
            masked = last(torch.ones(8, 101, 13))
            assert (masked == 0).any() and torch.equal(masked, masked[0].expand_as(masked))
    model.eval()
    plain.eval()
    with torch.no_grad():
        assert torch.equal(model(batch), plain(batch))
    cfg = job.config()
    opt, _ = optimizer(model, cfg)
    assert opt.param_groups[0]["weight_decay"] == job.params.decay
    loader = dloader(items)
    epoch_pass(model, loader, cfg, CPU, opt)
    prior = {k: v.clone() for k, v in model.state_dict().items()}
    rng = torch.get_rng_state()
    before = torch.are_deterministic_algorithms_enabled()
    first = train.predict(model, items, CPU)
    second = train.predict(model, items, CPU)
    train.check_state(model, prior)
    assert np.array_equal(first, second) and torch.equal(rng, torch.get_rng_state())
    assert model.training and before == torch.are_deterministic_algorithms_enabled()
    with pytest.raises(RuntimeError):
        with train.deterministic(model, CPU):
            assert torch.are_deterministic_algorithms_enabled()
            raise RuntimeError("中断")
    assert model.training and before == torch.are_deterministic_algorithms_enabled()


def dloader(items):
    return train.make_loader(items, 8, pin=False)


@pytest.mark.parametrize("variant,kind,percent", [
    ("a", "a", 0), ("s", "s", 0), ("ad20", "a", 20), ("sd10", "s", 10),
    ("grid", "grid", 0), ("stemp", "temp", 0), ("common", "a", 0)])
def test_legacy_equivalence(variant, kind, percent):
    case = old.Case("gin", variant, 801)
    job = d.Dose("gin", kind, 2 if variant in ("a", "ad20") else 4,
                 1 if variant in ("a", "ad20") else 0, percent, 911)
    assert job.config() == case.config() and job.params == case.params
    seed_all(18)
    model = d.build(job, job.config())
    seed_all(18)
    reference = old.build(case, case.config())
    assert parameters(model) == parameters(reference)
    x = packed(synthetic(12, 13))(list(range(12)))
    for mode in (False, True):
        seed_all(41)
        logits = model.train(mode)(x)
        seed_all(41)
        assert torch.equal(logits, reference.train(mode)(x))


def test_trial_once(tmp_path, monkeypatch):
    reg = dict(commit="1"*40, data=dict(seed=data.SPLIT), versions=train.versions())
    # V 必须为 5000 张，不能把 20 张合成小样的百分比当作正式正确数。
    val = data.Packed(torch.randn(10000, 5), torch.tensor([[0, 1], [1, 0]]).repeat(1, 5000),
                      torch.arange(5000) % 10, torch.arange(5001)*2, torch.arange(5001)*2)
    dev = packed(synthetic(20, 541)), val
    job = d.Dose("gin", "s", 4, 0, 10, 911)
    monkeypatch.setattr(train, "should_stop", lambda cfg, epoch, lr, elapsed: epoch == 2)
    train.learn(job, tmp_path, reg, CPU, 0, dev)
    folder, p = folders(tmp_path, job)
    row = read(p)
    assert row["epochs"] == 2 and row["last_sha256"] == sha256(folder/"last.pt")
    check_checkpoint(folder, row)
    with pytest.raises(ValueError):
        train.learn(job, tmp_path, reg, CPU, 0, dev)
    monkeypatch.setattr(train, "read_row", lambda *a: row)
    train.replay(tmp_path, job, reg, CPU, 0, dev)
    probe = read(tmp_path/"reload"/(job.key+".json"))
    assert probe["val"] == validation_count(row["val_score"])
    with pytest.raises(ValueError):
        train.restore(tmp_path, job, reg, CPU, 1)
    hold = packed(synthetic(20, 543))
    train.holdout(tmp_path, job, reg, CPU, 0, hold, "3"*64)
    r = read(tmp_path/"holdout"/(job.key+".json"))
    assert sum(unpack_bits(r["bitmap"], size=len(hold))) == r["correct"]
    monkeypatch.setattr(train, "predict", lambda *a: pytest.fail("不允许二次测量 H"))
    with pytest.raises(FileExistsError):
        train.holdout(tmp_path, job, reg, CPU, 0, hold, "3"*64)


def test_static_lanes():
    base = d.for_card(d.base_jobs(), 0)
    jobs = [j for j in d.for_card(d.screen_jobs(d.GIN_A), 0)
            if j.family == "gcn" and j.kind == "a"]
    assert len(base) == 6 and len(jobs) == 5
    assert budget.lane_bound(base, 4) == 320*4
    assert budget.lane_bound(jobs, 4) == 448*4
    assert budget.lane_bound([], 4) == 0


def test_budget_boundaries():
    obs = [dict(arch=a, side=s, lanes=n, card=c, train_seconds=n*.5, val_seconds=n*.1,
                peak=n*2**30) for c in range(2) for a, s, n in budget.cases()]
    full = budget.estimate(obs)
    assert full["feasible"] and full["include_temp"] and full["reduced"][0] < full["full"][0]
    mid = (full["reduced"][0]+full["full"][0])/2 - budget.RESERVE
    scale = (budget.HOURS-budget.RESERVE)/mid
    reduced = budget.estimate([dict(j, train_seconds=j["train_seconds"]*scale,
                                    val_seconds=j["val_seconds"]*scale) for j in obs])
    assert reduced["feasible"] and not reduced["include_temp"]
    assert not budget.estimate([dict(j, train_seconds=500.) for j in obs])["feasible"]
    with pytest.raises(ValueError):
        budget.estimate(obs[:-1])


def test_stats_protection_and_zero():
    y = np.full(8, 3200)
    t = {"gin-A0": y+2000, "gin-Ap": y.copy()}
    v = {"gin-A0": y, "gin-Ap": y}
    h = {"gin-A0": y+48, "gin-Ap": y}
    assert not stats.impaired(t, v, h, 0)
    assert stats.impaired(t, v, h, 1) == {"gin-Ap": ["H"]}
    v["gin-A0"] = y+50
    assert stats.impaired(t, v, h, 0) == {"gin-Ap": ["V"]}
    t["gin-Ap"][0] += 1
    assert not stats.impaired(t, v, h, 1)
    assert stats.policy([1, 1], [.1, 2], [.01, 2], []) == "左侧领先"
    assert stats.policy([-1, -1], [-2, -.1], [-2, -.01], []) == "右侧领先"
    assert stats.policy([1, 1], [0, 2], [.01, 2], []) == "未定"
    assert stats.policy([0, 0], [-.5, .5], [-.9, .9], []) == "实用相当"
    assert stats.policy([0, 0], [-.5, .5], [-1, .9], []) == "未定"
    assert stats.policy([1, 1], [.1, 2], [.01, 2], ["失训"]) == "未定"
    groups = {k: [j.key for j in g] for k, g in d.panel(choose(d.BASES[0], 0)).items()}
    hit = np.zeros((8, 5000), dtype=np.uint8)
    hit[:, :3200] = 1
    data = {k: hit.copy() for k in groups}
    data["gin-Ap"][:, 3200:3250] = 1
    data["gin-A0"] = data["gin-Ap"]
    res = stats.analyze(*stats.MAIN[0], 41001, groups, data, {}, {}, draws=1024)
    assert res["delta"] == 1. and res["raw"] == "左侧领先" and res["verdict"] == "未定"
    same = stats.analyze(*stats.SECONDARY[8], 41012, groups, data, {}, {}, draws=64)
    assert same["shared"] and same["welch"]["nominal"] == [0., 0.]
    data["gcn-Sp"][:, 3200:3270] = 1
    res = stats.analyze(*stats.SECONDARY[7], 41011, groups, data, {}, {}, draws=64)
    assert res["delta"] == -2.4
