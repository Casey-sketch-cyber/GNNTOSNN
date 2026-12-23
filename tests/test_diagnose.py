from copy import deepcopy
from pathlib import Path

import pytest
import torch
from conftest import make_model
from test_training import toy_data
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv

from gnn2snn.config import Config
from gnn2snn.teachers.model import original_teacher
from scripts import diagnose as diag


def baseline(dataset):
    return original_teacher(Config.load(Path("configs") / dataset / "gin_plus.json"))


def test_l2_after_each_hidden_only():
    model = baseline("mnist-sp")
    head = deepcopy(model.head)
    x = torch.randn((8, model.cfg.width))
    expected = x
    for layer in head:
        expected = layer(expected)
        if isinstance(layer, nn.ReLU):
            expected = F.normalize(expected, dim=1)
    diag.change_one(model, "readout_l2")
    torch.testing.assert_close(model.head(x), expected)
    assert sum(isinstance(layer, diag.ReadoutReLU) for layer in model.modules()) == 2
    with pytest.raises(ValueError):
        diag.change_one(make_model("mnist-sp", "gcn_plus"), "readout_l2")


def test_neighbors_match_zero_edge_gine():
    model = baseline("cifar10-sp").double()
    conv = model.blocks[0].conv
    reference = GINEConv(deepcopy(conv.nn))
    reference.load_state_dict(conv.state_dict())
    x = torch.randn(5, model.cfg.width, dtype=torch.float64, requires_grad=True)
    edges = torch.tensor([[0, 2, 2, 3], [1, 0, 2, 0]])
    target = reference(x, edges, x.new_zeros(4, model.cfg.width))
    diag.change_one(model, "positive_neighbors")
    with pytest.raises(ValueError, match="原版"):
        diag.change_one(model, "positive_neighbors")
    output = model.blocks[0].conv(x, edges)
    torch.testing.assert_close(output, target)
    torch.testing.assert_close(
        torch.autograd.grad(output.sum(), x)[0], torch.autograd.grad(target.sum(), x)[0]
    )


def test_training_scale_includes_bias_and_keeps_eval_exact():
    model = baseline("cifar10-sp").double()
    reference = deepcopy(model)
    diag.change_one(model, "loss_homogeneous")
    assert model.state_dict().keys() == reference.state_dict().keys()
    for key, value in model.state_dict().items():
        assert torch.equal(value, reference.state_dict()[key])
    classifier = model.head[-1]
    h = torch.randn(16, model.cfg.width, dtype=torch.double).relu()
    h[0].zero_()
    h.requires_grad_()
    logits = classifier(h)
    weight = torch.cat((classifier.weight, classifier.bias[:, None]), dim=1)
    h_aug = torch.cat((h, h.new_ones((len(h), 1))), dim=1)
    expected = F.normalize(h_aug, dim=1) @ weight.T
    torch.testing.assert_close(logits, expected)
    target = torch.arange(len(h)) % 10
    args = (h, classifier.weight, classifier.bias)
    grad = torch.autograd.grad(F.cross_entropy(logits, target), args)
    explicit = torch.autograd.grad(F.cross_entropy(expected, target), args)
    torch.testing.assert_close(grad, explicit)
    model.eval()
    raw = classifier(h)
    assert torch.equal(raw, reference.head[-1](h))
    assert torch.equal(raw.argmax(dim=1), logits.argmax(dim=1))
    assert not torch.allclose(logits, raw)
    with pytest.raises(ValueError):
        diag.change_one(baseline("mnist-sp"), "loss_homogeneous")


@pytest.mark.parametrize("variant", diag.VARIANTS)
def test_no_test_read_even_after_resume(monkeypatch, tmp_path, variant):
    graphs = toy_data()[:32]
    dataset = "mnist-sp"
    if variant == "loss_homogeneous":
        dataset = "cifar10-sp"
        for graph in graphs:
            graph.x = F.pad(graph.x, (0, 2))
    calls = []

    def loader(path, dataset, split):
        assert split in ("train", "val")
        calls.append(split)
        return graphs

    monkeypatch.setattr(diag, "load_split", loader)
    monkeypatch.setattr(diag.Config, "epochs", property(lambda self: 3))
    args = dict(
        path=Path("configs") / dataset / "gin_plus.json",
        data=tmp_path,
        seed=0,
        variant=variant,
        device=torch.device("cpu"),
    )
    reference = diag.run(**args, output=tmp_path / "whole")
    assert calls == ["train", "val"]
    assert reference["mode"] == "validation_only" and "test_score" not in reference
    original = diag.epoch_pass
    count = 0

    def interrupt(*args):
        nonlocal count
        count += 1
        if count == 3:
            raise InterruptedError
        return original(*args)

    monkeypatch.setattr(diag, "epoch_pass", interrupt)
    out = tmp_path / "restart"
    with pytest.raises(InterruptedError):
        diag.run(**args, output=out)
    actual = diag.run(**args, output=out, resume=True)
    assert actual["selected_epoch"] == reference["selected_epoch"]
    assert actual["weights_sha256"] == reference["weights_sha256"]
    assert calls == ["train", "val"] * 3
    with pytest.raises(FileExistsError):
        diag.run(**args, output=out, resume=True)
