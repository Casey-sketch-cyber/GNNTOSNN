"""04f 的合成前向、干预边界、旧档复用和判据测试。"""
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.fixture(scope="module")
def m():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import gin_mechanism
        torch.set_num_threads(1)
        yield gin_mechanism


def example(count=7):
    from batch_packed import synthetic
    from gin_inputs import make_loader, packed
    return next(iter(make_loader(packed(synthetic(count, 404)), count, pin=False)))


def fresh(family, variant):
    from gin_mechanism import Case, build
    from gin_learn import seed_all
    c = Case(family, variant, 801)
    seed_all(c.seed)
    return build(c, c.config())


def test_matrix_and_budget(m):
    from gin_mech_run import selected, metadata, estimate
    items = m.cases()
    assert len(items) == len({c.key for c in items}) == 192
    assert sum(c.old for c in items) == 22
    assert sum(not c.old and c.stage != "secondary" for c in items) == 146
    for bad in [("gin", "gate", 801), ("plus", "ad10", 801), ("plus", "a", 806)]:
        with pytest.raises(ValueError):
            m.Case(*bad)
    for seconds, count in [(1., 192), (8., 180)]:
        budget = estimate(dict(astrong=seconds, sstrong=seconds))
        meta = metadata(m.LOCK, budget, 0)
        assert len(selected(meta)) == count
        assert len(selected(meta, True)) == 22
        assert budget["total"] <= 44.
        if seconds == 8.:
            assert set(budget["excluded"]) == set(m.CROSS)
        budget["total"] = 0
        with pytest.raises(ValueError):
            metadata(m.LOCK, budget, 0)
    with pytest.raises(ValueError):
        estimate({"astrong": -1, "sstrong": 1})


@pytest.mark.parametrize("family", ["gin", "plus"])
@pytest.mark.parametrize("side", ["a", "s"])
def test_no_change_equals_04e(m, family, side):
    from gin_learn import network, optimizer, parameters, seed_all
    case = m.Case(family, side, 801)
    batch = example()
    runs = []
    for j, make in [(case.base, network), (case, m.build)]:
        seed_all(j.seed)
        cfg = j.config()
        model = make(j, cfg)
        opt, _ = optimizer(model, cfg)
        start = parameters(model)
        scores = model(batch)
        torch.nn.functional.cross_entropy(scores, batch.y).backward()
        grad = torch.cat([v.grad.flatten() for v in model.parameters()]).clone()
        if cfg.clip_norm:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
        opt.step()
        runs.append((start, scores.detach(), grad, parameters(model)))
    a, b = runs
    assert a[0] == b[0] and a[3] == b[3] and a[0] != a[3]
    assert torch.equal(a[1], b[1]) and torch.equal(a[2], b[2])


def test_full_matrix_init_and_backward(m):
    from gin_learn import optimizer, parameters
    batch = example(5)
    for c in m.cases():
        if c.seed != 801:
            continue
        model = fresh(c.family, c.variant)
        reference = fresh(c.family, "a")
        cfg = c.config()
        if c.variant == "ainit":
            for (key, value), (k, v) in zip(model.named_parameters(), reference.named_parameters(), strict=True):
                assert k == key and torch.equal(value, v/100 if key.startswith("heads.") else v)
        else:
            assert parameters(model) == parameters(reference)
        expected = 0 if not c.steps else (8 if c.family == "gin" else
                                         {"head": 20, "gate": 16}.get(c.variant, 21))
        nodes = [s for s in model.modules() if isinstance(s, m.Steps)]
        assert len(nodes) == expected
        assert all(s.steps == 8 and s.node.v_threshold == c.params.threshold for s in nodes)
        opt, _ = optimizer(model, cfg)
        assert opt.param_groups[0]["weight_decay"] == c.params.decay
        if c.variant in m.CROSS:
            assert (cfg.batch_size, cfg.epochs, cfg.clip_norm, cfg.warmup, cfg.lr) == (16, 200, 1., 5, .001)
            assert isinstance(opt, torch.optim.AdamW) and model.cfg.model == "gin"
        if c.variant in ("anodrop", "snodrop"):
            assert sum(hasattr(x, "p") and x.p == 0. for x in model.modules()) == 15
        scores = model(batch)
        assert scores.shape == (5, 10)
        scores.square().mean().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        model.eval()
        with torch.no_grad():
            assert torch.equal(model(batch), model(batch))


def test_ste_dead_drop_and_postbn(m):
    for th in (2., 4.):
        x = torch.tensor([-1., 0., th/10, th/8, th/2, th, th+1], requires_grad=True)
        y = m.Static("grid", th)(x)
        assert y.tolist() == [0, 0, 0, .125, .5, 1., 1.]
        y.sum().backward()
        assert torch.equal(x.grad, torch.tensor([0., 0., 1., 1., 1., 1., 0.])/th)
    assert m.Static("dead", 4.)(torch.tensor([0., .5, 2.25, 4., 5.])).tolist() == [0, 0, .5, 1., 1.]
    drop = fresh("gin", "sd10").blocks[0].mlp[-1]
    x = torch.ones((8, 19, 110))
    a, b = drop(x), drop(x)
    assert a.eq(0).any() and a.eq(a[:1]).all() and not torch.equal(a, b)
    assert torch.equal(drop.eval()(x), x)
    post = fresh("gin", "spost")
    assert all(isinstance(b.residual_bn, m.JointBN) and not b.residual_bn.affine for b in post.blocks)
    probe = example()
    base = fresh("gin", "s").eval()(probe)
    assert torch.equal(fresh("gin", "stemp").eval()(probe), base/100)


@pytest.mark.parametrize("family", ["gin", "plus"])
def test_grid_and_feedback_whole_net(m, family):
    batch = example(9)
    grid, rate = fresh(family, "grid").eval(), fresh(family, "rate").eval()
    rate.load_state_dict(grid.state_dict(), strict=True)
    values = []
    for layer in rate.modules():
        if isinstance(layer, m.Steps):
            layer.register_forward_hook(lambda _, x, y: values.append(y.detach()))
    with torch.no_grad():
        x, y = grid(batch), rate(batch)
    assert len(values) == (8 if family == "gin" else 21)
    assert all(z.shape[0] == 8 and z.eq(z[0]).all() for z in values)
    torch.testing.assert_close(x, y, atol=1e-4, rtol=1e-5)


def test_gate_broadcast_and_gain(m):
    batch = example()
    gate = fresh("plus", "gate").eval()
    block = gate.blocks[0]
    dimensions = []
    for mod in (block.conv.gate, block.conv.conv.nn[1], block.norm1, block):
        mod.register_forward_hook(lambda _, ix, z: dimensions.append((ix[0].ndim, z.shape)))
    with torch.no_grad():
        scores = gate(batch)
    assert scores.shape == (7, 10)
    assert [n for n, _ in dimensions] == [2, 2, 3, 2]
    assert dimensions[0][1] == (batch.x.shape[0], 60)
    assert all(s == (8, batch.x.shape[0], 60) for _, s in dimensions[1:])
    repeated = fresh("plus", "gate").eval()
    for module in gate.memories:
        module.reset()
    x = repeated.embed(batch.x).expand(8, -1, -1)
    torch.testing.assert_close(block(gate.embed(batch.x), batch.edge_index),
                               repeated.blocks[0](x, batch.edge_index), atol=1e-5, rtol=1e-5)
    plain, scaled = fresh("plus", "s"), fresh("plus", "twice")
    for b, q in zip(plain.blocks, scaled.blocks, strict=True):
        x = torch.rand(6, 60)*4
        assert torch.equal(q.conv.gate(x), 2*b.conv.gate(x))


def test_values_and_bad_bit_counts(m, monkeypatch):
    import gin_mech_probe as probe
    from batch_packed import synthetic
    from gin_inputs import packed
    monkeypatch.setattr(probe, "WINDOW", 128)
    monkeypatch.setattr(probe, "SIZES", {"train": 128, "val": 20})
    data = packed(synthetic(128, 7)), packed(synthetic(20, 8))
    for name, count in [("a", 0), ("rate", 8)]:
        c = m.Case("gin", name, 801)
        r = probe.measure(fresh("gin", name), c, data, torch.device("cpu"))
        acts = r["activities"]
        assert acts["graphs"] == 128 and len(acts["layers"]) == 8
        assert sum(x["histogram"] is not None for x in acts["layers"].values()) == count
        assert probe.unpack_bits(r["val"]["bits"], 20).sum() == r["val"]["correct"]
        with pytest.raises(ValueError):
            probe.unpack_bits(r["val"]["bits"] + "00", 20)
    flags = np.arange(5000) % 2
    assert np.array_equal(probe.unpack_bits(probe.packed_bits(flags)), flags)


def test_main_contrasts_and_boundaries(m):
    from gin_mech_stats import PRIMARY, decide, evaluate
    assert len(PRIMARY) == 6
    assert decide(1.94, 1.94, 1.94, [(0.1, 3), (.2, 3)], []) == "recovery"
    assert decide(1.94, 1.93, 1.94, [(0.1, 3), (.2, 3)], []) == "unclear"
    assert decide(1.94, None, 1.94, [(0.1, 3), (.2, 3)], ["rate"]) == "contribution"
    assert decide(1.94, None, 1.94, [(0., 3), (.2, 3)], []) == "unclear"
    assert decide(0., 0., 1.448, [(-1., 1), (-1., 1.448)], []) == "unclear"
    assert decide(0., 0., 1.448, [(-1., 1), (-1., 1.44)], []) == "below"
    assert decide(0., 0., 1.448, [(-1., 1), (-1., 1.44)], ["flag"]) == "unclear"
    for i, (_, family, weights, _, _) in enumerate(PRIMARY, 1):
        n = 6 if family == "gin" else 5
        left = ("ad10", "snodrop", "apost", "acap", "s", "head")[i-1]
        train = {k: [36000]*n for k in weights}
        hits = {k: np.zeros((n, 5000), dtype=np.uint8) for k in weights}
        hits[left][:, :500] = 1
        result = evaluate(i, hits, train, 160)
        assert result["delta"] == 10 and result["seed"] == 40400 + i
        assert result["verdict"] == ("contribution" if i == 5 else "recovery")
        hits[left][:] = 1 - hits[left]
        for k in weights:
            if k != left:
                hits[k][:] = 1
        assert evaluate(i, hits, train, 160)["verdict"] == "below"
        if i != 5:
            train[left] = [33750]*n
            low = evaluate(i, hits, train, 160)
            assert low["verdict"] == "unclear" and low["flagged"] == [left]


def test_matching_eval_and_resume(m, monkeypatch, tmp_path):
    from batch_packed import synthetic
    from gin_inputs import packed
    import gin_learn as learn
    from gin_mech_stats import paired_cross
    rng = np.random.default_rng(78)
    z = rng.integers(-2, 3, (6, 50), dtype=np.int16)
    actual = paired_cross(z, 78, draws=64)
    rng = np.random.default_rng(78)
    rows = rng.integers(0, 6, (64, 6))
    cols = rng.integers(0, 50, (64, 50), dtype=np.int32)
    expected = [100*z[a][:, b].mean() for a, b in zip(rows, cols, strict=True)]
    np.testing.assert_allclose(actual["adjusted"], np.quantile(expected, [.025/6, 1-.025/6]))
    monkeypatch.setattr(m.StudyConfig, "epochs", property(lambda self: 2))
    c = m.Case("gin", "sd10", 801)
    pair = packed(synthetic(9, 7)), packed(synthetic(7, 8))
    first, second = tmp_path / "one", tmp_path / "two"
    for root, pause in [(first, None), (second, 1), (second, None)]:
        learn.learn(c, root, "syn", torch.device("cpu"), 0, pair, pause=pause, build=m.build)
    a, b = [learn.read(learn.folders(r, c)[1]) for r in (first, second)]
    assert a["init"] == b["init"] and a["shuffle"] == b["shuffle"]
    assert [r["val_loss"] for r in a["history"]] == [r["val_loss"] for r in b["history"]]
    weights = [learn.check_checkpoint(learn.folders(r, c)[0], rec)
               for r, rec in ((first, a), (second, b))]
    assert all(torch.equal(v, weights[1][k]) for k, v in weights[0].items())


def test_budget_rejects_same_directory_gpu_job(m, monkeypatch):
    import gin_mech_budget as budget
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-synthetic")
    monkeypatch.setattr(budget.guard, "check_card", lambda: {"card": 0, "other_processes": 0})
    monkeypatch.setattr(budget.guard, "gpu_pids", lambda card: {budget.os.getpid(), 17430981})
    monkeypatch.setattr(budget.mp, "get_context", lambda *_: pytest.fail("不得派发计时"))
    with pytest.raises(ValueError, match="空卡"):
        budget.timing()
