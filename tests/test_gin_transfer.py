"""04g 合成图自检。这里不访问服务器数据或真实训练权重。"""
import copy
from pathlib import Path

import pytest
import torch
from torch import nn


@pytest.fixture(scope="module")
def study():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import gin_transfer
        torch.set_num_threads(1)
        yield gin_transfer


def example(seed=76):
    from batch_packed import synthetic
    from gin_inputs import packed
    return packed(synthetic(16, seed))(range(16))


def original(study, job):
    torch.manual_seed(job.seed)
    return study.network(job.base, job.config())


def prepared(study, job, monkeypatch):
    model = original(study, job)
    reference = study.reference(job)
    # Windows CPU 与 Linux CUDA 安装的随机初始化存在末位差异。
    # 单测用本地未改动的同种子模型，生产入口仍逐项核对原训练摘要。
    reference["init"] = study.parameters(model)[1]
    monkeypatch.setattr(study, "reference", lambda _: reference)
    torch.manual_seed(job.seed)
    return model, study.build(job, job.config())


def test_matrix_and_shared_parameters(study):
    import gin_transfer_run as run
    assert len(study.jobs()) == 10 and len(study.sites()) == 16
    with pytest.raises(ValueError):
        study.Transfer("s", 806)
    shared = {}
    for job in study.jobs().values():
        model = original(study, job)
        baseline = dict(model.named_parameters())
        rng = torch.get_rng_state()
        assert study.parameters(model)[0] == 115330
        study.add_norms(model, job)
        params = dict(model.named_parameters())
        assert torch.equal(torch.get_rng_state(), rng)
        assert all(params[name] is p for name, p in baseline.items())
        assert len(params)-len(baseline) == 32
        count, init = study.parameters(model)
        assert count == 117850 and shared.setdefault(job.seed, init) == init
        assert job.config().epochs == 200
        assert job.params.threshold == (2. if job.steps else None)
        assert job.params.dropout == .05
        assert job.config().lr == .001 and job.config().weight_decay == 1.e-5
        assert len([m for m in model.modules() if isinstance(m, study.Steps)]) == (21 if job.steps else 0)
    assert len(set(shared.values())) == 5
    values = {j.key: shared[j.seed] for j in study.jobs().values()}
    rows = run.metadata(study.LOCK, values)["matrix"]
    assert set(rows) == set(values)
    values[next(iter(values))] = "b"*64
    with pytest.raises(RuntimeError, match="两侧初值不同"):
        run.metadata(study.LOCK, values)


@pytest.mark.parametrize("side", ["a", "s"])
def test_identity_and_actual_path(study, monkeypatch, side):
    job = study.Transfer(side, 801)
    old, new = prepared(study, job, monkeypatch)
    assert study.initial(job) == study.parameters(new)
    expected = nn.ReLU if side == "a" else study.Steps
    assert isinstance(new.head[1], expected)
    assert all(isinstance(block.conv.gate, expected) for block in list(new.blocks)[1:])
    original_input, branches, shapes = [], [], []
    new.blocks[0].register_forward_pre_hook(lambda m, args: original_input.append(args[0].clone()))
    new.blocks[0].conv.conv.register_forward_pre_hook(lambda m, args: branches.append(args[0]))
    for name, width in study.sites().items():
        module = new.get_submodule(name)
        assert type(module.before) is (nn.BatchNorm1d if side == "a" else study.JointBN)
        assert module.before.num_features == width
        assert isinstance(module.activation, expected)
        module.before.register_forward_pre_hook(lambda m, args: shapes.append(tuple(args[0].shape)))
    batch = example()
    scores = new.train()(batch)
    assert scores.shape == (16, 10) and torch.isfinite(scores).all()
    assert len(shapes[0]) == 2 and len(shapes) == 16
    assert all(len(s) == (2 if side == "a" else 3) for s in shapes[1:])
    assert torch.equal(original_input[0], branches[0][1])
    assert branches[0][0].ndim == (2 if side == "a" else 3)
    assert not torch.equal(branches[0][0], original_input[0])
    nn.functional.cross_entropy(scores, batch.y).backward()
    for name in study.sites():
        grad = new.get_submodule(name).before.weight.grad
        assert grad is not None and torch.isfinite(grad).all()
    # 原模型尚未更新，另建同初值的新模型并把新增的 BN 换成严格恒等。
    torch.manual_seed(job.seed)
    neutral = study.build(job, job.config()).eval()
    for name in study.sites():
        neutral.get_submodule(name).before = nn.Identity()
    with torch.no_grad():
        for item in (batch, example(77), batch):
            assert torch.equal(old.eval()(item), neutral(item))


def test_handover_does_not_read_scores(study, tmp_path, monkeypatch):
    from gin_transfer_run import handover, released, HANDOVER_LOCK
    import gin_mech_gate as gate
    from test_gin_quarantine import prepare_logs

    prepare_logs(gate, tmp_path, monkeypatch)
    proof = handover(tmp_path, 1)
    assert proof["required"] == 146 and proof["passed"] == 145
    assert set(proof["isolated"]) == {gate.FAILED}
    assert dict(proof, commit=HANDOVER_LOCK) == released(1, HANDOVER_LOCK)
    with pytest.raises(ValueError, match="只允许使用 1 卡"):
        handover(tmp_path, 0)
    path = tmp_path / "logs/g4f_main1/plus-2.log"
    path.write_bytes(path.read_bytes()+b"verified gin-spost-s801-T8\n")
    with pytest.raises(ValueError, match="不得出现"):
        handover(tmp_path, 1)


def test_pair_and_foreign_seed(study, monkeypatch):
    job = study.Transfer("s", 803)
    _, model = prepared(study, job, monkeypatch)
    with pytest.raises(ValueError, match="共享参数"):
        torch.manual_seed(804)
        study.build(job, job.config())
    row = copy.deepcopy(study.reference(job))
    row["parameters"], row["init"] = study.parameters(model)
    study.check_pair(job, row)
    row["shuffle"][3] = "wrong"
    with pytest.raises(ValueError, match="采样"):
        study.check_pair(job, row)


def test_resume_requires_original_probe_card(study, tmp_path, monkeypatch):
    import gin_transfer_run as run
    counts = []
    monkeypatch.setattr(run, "learn", lambda *a, **kw: None)
    monkeypatch.setattr(run, "read_row", lambda *a: {"card": 1})
    monkeypatch.setattr(run, "probe", lambda *a, **kw: counts.append(a[4]))
    job = study.Transfer("s", 801)
    args = (tmp_path, tmp_path / "trial", job, study.LOCK, torch.device("cpu"))
    with pytest.raises(ValueError, match="原卡"):
        run.train_and_probe(*args, 0, None)
    assert not counts
    run.train_and_probe(*args, 1, None)
    assert counts == [1]


def test_preflight_never_registers(study, monkeypatch, tmp_path):
    import gin_transfer_run as run
    import sys

    seen = []
    monkeypatch.setattr(run.guard, "thread_counts", lambda: None)
    monkeypatch.setattr(run, "source", lambda: run.HANDOVER_LOCK)
    monkeypatch.setattr(run.guard, "personal_dir", lambda: tmp_path)
    monkeypatch.setattr(run.guard, "check_storage", lambda *a: None)
    monkeypatch.setattr(run, "inputs", lambda *a: None)
    monkeypatch.setattr(run, "registry", lambda *a, **kw: pytest.fail("预检不可登记"))
    # 这里只测入口和不可写约束。十次逐张量初值核对在原 Linux 环境执行。
    monkeypatch.setattr(run, "initial_hashes", lambda: {k: f"{v.seed:064x}" for k, v in run.jobs().items()})
    monkeypatch.setattr(run.gate, "evidence", lambda p, models: seen.append((p, models)))
    monkeypatch.setattr(sys, "argv", ["entry", "preflight"])
    run.main()
    assert seen == [(tmp_path / run.PREVIOUS, True)]
    assert not list(tmp_path.iterdir())
    (tmp_path / (run.NAME+".register.json")).write_text("old")
    with pytest.raises(FileExistsError, match="登记"):
        run.main()
