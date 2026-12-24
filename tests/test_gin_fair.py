"""04e 仅合成图和既有开发凭据。"""
import json
from dataclasses import replace
from pathlib import Path

import pytest
import torch


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import gin_fair as fair
    import gin_inputs as inputs
    import gin_study as study
    import gin_learn as learn
    import batch_packed as batch
    torch.set_num_threads(1)
    return study, fair, learn, inputs, batch


def test_real_matrix(api):
    s, f, learn, _, _ = api
    assert f.sha256(f.EVIDENCE) == f.INPUT_SHA
    assert f.read(f.EVIDENCE)["matrix"] == s.matrix()
    for arm in s.ARMS:
        rows = s.screening(arm, arm == "gin-a")
        assert len(set(t.params for t in rows)) == len(rows)
        base = rows[s.control(arm)]
        original = json.loads((Path("configs/direct/cifar10-sp") / base.config_path.name).read_text())
        if arm.endswith("-s"):
            assert base.params.threshold == original["threshold"]
            assert base.params.factor == original["factor"]
        for job in rows:
            cfg = job.config()
            model = learn.network(job, cfg)
            opt, _ = learn.optimizer(model, cfg)
            assert opt.param_groups[0]["weight_decay"] == job.params.decay
            assert cfg.lr == job.params.factor * .001
            if job.steps:
                for m in model.memories:
                    if hasattr(m, "v_threshold"):
                        assert m.v_threshold == job.params.threshold
            assert job.steps == (0 if arm.endswith("-a") else 8)
            assert (cfg.epochs, cfg.warmup) == ((50, 1) if cfg.plus else (1000, 0))
            if cfg.plus:
                assert replace(job, seed=s.RECHECK).config().epochs == 200
            assert all(m.p == job.params.dropout for m in model.modules()
                       if isinstance(m, torch.nn.Dropout))


def test_ranking_and_deduplication(api):
    s, f, *_ = api
    def score(j):
        assert j.stage != "confirm"
        if j.arm == "gin-a" and j.index == 16:
            return 99.
        if j.index > 1:
            return 0.
        return [[60.02, 60.06], [60.04, 60.04]][j.index][j.seed-s.SEARCH]
    assert s.rank("gin-a", score) == [1, 0]
    assert s.winner("gin-a", score) == 0
    assert s.winner("plus-s", score) == 0
    assert s.winner("gin-a", score, True) == 16
    assert len(f.schedule("gin-a", "final", score)) == 3
    assert len(f.schedule("plus-s", "base-final", score)) == 7
    assert f.schedule("plus-s", "base", score) == f.schedule("plus-s", "best", score)
    assert f.schedule("gin-a", "extra", score)[0].index == 16
    assert [j.steps for j in f.schedule("plus-s", "sweep", score)] == [16, 16, 4, 4]
    assert f.selection(score) == dict.fromkeys(s.ARMS, 0) | {s.EXTRA: 16}
    with pytest.raises(ValueError):
        s.validation_count(59.833)
    with pytest.raises(ValueError):
        s.Job("plus-s", 0, 701, 4)
    with pytest.raises(ValueError):
        s.Job("plus-s", 0, 12, 8)
    with pytest.raises(ValueError):
        f.schedule("gin-a", "sweep", score)


def test_input_and_unseen_guard(api, monkeypatch):
    s, f, _, inputs, batch = api
    ds = batch.synthetic(267, 3)
    for mode in ("train", "val"):
        for n in (128, 16):
            assert inputs.parity(ds, mode, n)["examples"] == 267
    monkeypatch.setattr(inputs, "load_split", lambda *a: pytest.fail("不能加载测试集"))
    with pytest.raises(ValueError):
        inputs.devdata(None, "test")
    with pytest.raises(ValueError):
        f.score_reader(None, "abc")(s.Job("gin-a", 0, 801, 0))


@pytest.mark.parametrize("name", ["plus", "gin"])
def test_initial_hash_and_unoptimized_gradients(api, name):
    s, _, learn, inputs, batch = api
    from gnn2snn.teachers.engine import optimization
    a, b = [s.jobs(name + "-" + arm, [0], [801])[0] for arm in ("a", "s")]
    models, hashes = [], []
    for j in (a, b):
        learn.seed_all(j.seed)
        models.append(learn.network(j, j.config()))
        hashes.append(learn.parameters(models[-1]))
    assert hashes[0] == hashes[1]
    ds = batch.synthetic(7, 3)
    fast = inputs.packed(ds)
    for j in (a, b):
        opt_trajectories = []
        cfg = j.config()
        for data, init in ((ds, optimization), (fast, learn.optimizer)):
            learn.seed_all(801)
            model = learn.network(j, cfg)
            opt, _ = init(model, cfg)
            loader = inputs.make_loader(data, 4, torch.Generator().manual_seed(801), False)
            row = learn.epoch_pass(model, loader, cfg, torch.device("cpu"), opt)
            opt_trajectories.append((learn.parameters(model), row["score"], row["loss"]))
        assert opt_trajectories[0] == opt_trajectories[1]


@pytest.mark.parametrize("arm", ["gin-a", "plus-s"])
def test_resume_and_audit(api, monkeypatch, tmp_path, arm):
    s, f, learn, inputs, batch = api
    monkeypatch.setattr(s.StudyConfig, "epochs", property(lambda self: 3))
    monkeypatch.setattr(s.StudyConfig, "warmup", property(lambda self: 0))
    inputs_ = (inputs.packed(batch.synthetic(18, 4)), inputs.packed(batch.synthetic(11, 5)))
    a = s.jobs(arm, [1], [801])[0]
    one, two = tmp_path / "all", tmp_path / "resumed"
    for root, n in ((one, None), (two, 1), (two, None)):
        learn.learn(a, root, "abc", torch.device("cpu"), 0, inputs_, pause=n)
        if n:
            with pytest.raises(ValueError):
                learn.learn(a, root, "xyz", torch.device("cpu"), 0, inputs_)
    folder, path = learn.folders(two, a)
    full, resumed = [f.read(learn.folders(t, a)[1]) for t in (one, two)]
    assert not any(k.startswith("test") for k in resumed)
    assert full["shuffle"] == resumed["shuffle"]
    for x, y in zip(full["history"], resumed["history"], strict=True):
        for key in ("epoch", "train_loss", "val_loss", "train_score", "val_score", "lr"):
            assert x[key] == y[key]
    assert len(resumed["windows"]) == 2
    w = learn.check_checkpoint(folder, resumed)
    orig = learn.check_checkpoint(learn.folders(one, a)[0], full)
    assert all(torch.equal(w[k], orig[k]) for k in w)
    proxy = {**resumed, "device":"NVIDIA RTX 6000D", "peak_bytes": 23}
    learn.validate(proxy, a, "abc")
    for changed in (dict(test_score=20), dict(selected_epoch=0), dict(seed=804, key="bad")):
        with pytest.raises(ValueError):
            learn.validate({**proxy, **changed}, a, "abc")
    with pytest.raises(ValueError):
        learn.check_checkpoint(folder, dict(resumed, weights_sha256="0"*64))
