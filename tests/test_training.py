import json

import pytest
import torch
from conftest import ROOT, make_model, small_batch
from torch_geometric.data import Data

from gnn2snn.config import MODELS
from gnn2snn.direct_train import TimingPrototype
from gnn2snn.teachers import train
from gnn2snn.teachers.engine import cross_entropy, optimization, score, should_stop
from gnn2snn.teachers.state import sha256


def toy_data():
    generator = torch.Generator().manual_seed(871)
    return [
        Data(
            x=torch.rand((4, 3), generator=generator),
            edge_index=torch.tensor([[0, 1, 2], [1, 2, 0]]),
            y=torch.tensor([i % 10]),
        )
        for i in range(256)
    ]


@pytest.mark.parametrize("name", MODELS)
def test_smoke_resume_identical_cpu(name, tmp_path, monkeypatch):
    calls = []
    graphs = toy_data()

    def load(_, dataset, split):
        calls.append(split)
        return graphs

    monkeypatch.setattr(train, "load_split", load)
    config = ROOT / "configs/mnist-sp" / f"{name}.json"
    seed = 0 if name.endswith("_plus") else 41
    args = dict(config_path=config, data=tmp_path, seed=seed, device=torch.device("cpu"))
    reference = train.fit(**args, output=tmp_path / "continuous")
    path = tmp_path / "resumed"
    assert train.fit(**args, output=path, stop_after=1) is None
    report = train.fit(**args, output=path, resume=True)
    assert calls == ["train"] * 3
    assert report["mode"] == "smoke" and "test_score" not in report
    assert report["epochs"] == 2
    assert report["weights_sha256"] == sha256(path / report["weights_file"])
    assert report["weights_sha256"] == reference["weights_sha256"]
    for one, two in zip(report["history"], reference["history"], strict=True):
        for field in ("lr", "train_loss", "train_score", "val_loss", "val_score"):
            assert one[field] == two[field]
    with pytest.raises(FileExistsError):
        train.fit(**args, output=path, resume=True)


@pytest.mark.parametrize(("name", "seed", "selected"), [("mlp", 41, 2), ("gcn_plus", 0, 1)])
def test_selection_and_single_test(name, seed, selected, tmp_path, monkeypatch):
    # 仅用人造图，强制第二轮验证分数较低，验证两种权重选择和真正评估的时点。
    calls = []
    graphs = toy_data()

    def load(_, dataset, split):
        calls.append(split)
        return graphs[:4]

    original = train.epoch_pass
    fake_scores = iter([80, 70, 60])

    def run(model, loader, cfg, device, optimizer=None):
        row = original(model, loader, cfg, device, optimizer)
        if optimizer is None:
            row["score"] = next(fake_scores)
        return row

    monkeypatch.setattr(train, "load_split", load)
    monkeypatch.setattr(train, "epoch_pass", run)
    monkeypatch.setattr(train, "should_stop", lambda cfg, epoch, lr, seconds: epoch == 2)
    args = dict(
        config_path=ROOT / "configs/mnist-sp" / f"{name}.json",
        data=tmp_path,
        seed=seed,
        device=torch.device("cpu"),
        full=True,
        results=tmp_path / "reports",
    )
    report = train.fit(**args, output=tmp_path / "a")
    assert calls == ["train", "val", "test"]
    assert report["selected_epoch"] == selected
    assert report["val_score"] == (80 if selected == 1 else 70)
    assert report["test_score"] == 60
    path = tmp_path / f"reports/mnist-sp/{name}/seed{seed}.json"
    assert json.loads(path.read_text(encoding="utf-8")) == report
    with pytest.raises(FileExistsError):
        train.fit(**args, output=tmp_path / "b")
    assert calls.count("test") == 1


def test_training_rules():
    standard = make_model("mnist-sp", "gin")
    opt, scheduler = optimization(standard, standard.cfg)
    assert type(opt) is torch.optim.Adam
    assert scheduler.factor == 0.5 and scheduler.patience == 10
    assert not should_stop(standard.cfg, 999, 1e-5, 43199)
    assert should_stop(standard.cfg, 999, 1e-5, 43200)
    assert should_stop(standard.cfg, 1, 9e-6, 0)
    assert should_stop(standard.cfg, 1000, 0.001, 0)
    for dataset in ("mnist-sp", "pascalvoc-sp"):
        model = make_model(dataset, "gcn_plus")
        cfg = model.cfg
        opt, scheduler = optimization(model, cfg)
        assert isinstance(opt, torch.optim.AdamW)
        warmup = 10 if cfg.node_task else 5
        assert opt.param_groups[0]["lr"] / cfg.lr == pytest.approx(1e-6)
        assert opt.param_groups[0]["weight_decay"] == (0 if cfg.node_task else 1e-5)
        assert cfg.clip_norm == (None if cfg.node_task else 1)
        for i in range(1, 201):
            opt.step()
            scheduler.step()
            if i <= warmup:
                assert opt.param_groups[0]["lr"] / cfg.lr == pytest.approx(i / warmup)
        assert opt.param_groups[0]["lr"] == 0
        assert not should_stop(cfg, 199, 0, 43201) and should_stop(cfg, 200, 0, 0)


def test_node_weighting_and_global_f1():
    logits = torch.tensor([[1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [2.0, 3.0, 0.0]])
    y = torch.tensor([0, 0, 1])
    losses = -logits.log_softmax(-1)[torch.arange(3), y]
    expected = (losses[0] + losses[1] + 2 * losses[2]) / 4
    torch.testing.assert_close(cross_entropy(logits, y, True), expected)
    matrix = torch.tensor([[2, 1, 0], [0, 1, 0], [0, 0, 0]])
    assert score(matrix, True) == pytest.approx((4 / 5 + 2 / 3) / 2)
    assert score(matrix, False) == 75


@pytest.mark.parametrize("name", ["gcn", "gin", "monet", "gcn_plus", "gin_plus"])
def test_timing_prototype_backward_and_reset(name):
    teacher = make_model("mnist-sp", name)
    model = TimingPrototype(teacher)
    batch = small_batch("mnist-sp", torch.float32)
    torch.manual_seed(42)
    first = model(batch)
    first.square().sum().backward()
    assert any(isinstance(m, torch.nn.ReLU) for m in teacher.modules())
    assert not any(isinstance(m, torch.nn.ReLU) for m in model.modules())
    assert torch.isfinite(model.model.embed.weight.grad).all()
    assert model.model.embed.weight.grad.abs().sum() > 0
    torch.manual_seed(42)
    torch.testing.assert_close(first, model(batch))


@pytest.mark.parametrize("collision", [True, False])
def test_conflicting_or_interrupted_test_never_replayed(tmp_path, monkeypatch, collision):
    graphs = toy_data()
    result = tmp_path / "reports/mnist-sp/mlp/seed41.json"
    marker = result.with_suffix(".test-started.tmp")
    tested = []

    def load(_, dataset, split):
        if split == "test" and collision:
            # 模拟另一个进程在本进程训练期间完成了相同设置。
            result.write_text("{}", encoding="utf-8")
        return graphs[:4]

    def run(model, loader, cfg, device, optimizer=None):
        if marker.exists():
            tested.append(True)
            raise InterruptedError("模拟评估被中断")
        return {"loss": 1.0, "score": 10.0, "seconds": 0.01}

    monkeypatch.setattr(train, "load_split", load)
    monkeypatch.setattr(train, "epoch_pass", run)
    monkeypatch.setattr(train, "should_stop", lambda *args: True)
    args = dict(
        config_path=ROOT / "configs/mnist-sp/mlp.json",
        data=tmp_path,
        seed=41,
        device=torch.device("cpu"),
        full=True,
        results=tmp_path / "reports",
        output=tmp_path / "job",
    )
    with pytest.raises(FileExistsError if collision else InterruptedError):
        train.fit(**args)
    assert marker.exists() == (not collision)
    with pytest.raises(FileExistsError):
        train.fit(**args, resume=True)
    assert len(tested) == (0 if collision else 1)
    if collision:
        assert result.read_text(encoding="utf-8") == "{}"
