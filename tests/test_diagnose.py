from copy import deepcopy
from pathlib import Path

import pytest
import torch
from conftest import make_model
from test_training import toy_data
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GINEConv

from scripts import diagnose as diag


def test_l2_after_each_hidden_only():
    model = make_model("mnist-sp", "gin_plus")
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
    model = make_model("cifar10-sp", "gin_plus").double()
    conv = model.blocks[0].conv
    reference = GINEConv(deepcopy(conv.nn))
    reference.load_state_dict(conv.state_dict())
    x = torch.randn(5, model.cfg.width, dtype=torch.float64, requires_grad=True)
    edges = torch.tensor([[0, 2, 2, 3], [1, 0, 2, 0]])
    target = reference(x, edges, x.new_zeros(4, model.cfg.width))
    diag.change_one(model, "positive_neighbors")
    output = model.blocks[0].conv(x, edges)
    torch.testing.assert_close(output, target)
    torch.testing.assert_close(
        torch.autograd.grad(output.sum(), x)[0], torch.autograd.grad(target.sum(), x)[0]
    )


@pytest.mark.parametrize("variant", ["readout_l2", "positive_neighbors"])
def test_no_test_read_even_after_resume(monkeypatch, tmp_path, variant):
    graphs = toy_data()[:32]
    calls = []

    def loader(path, dataset, split):
        assert split in ("train", "val")
        calls.append(split)
        return graphs

    monkeypatch.setattr(diag, "load_split", loader)
    monkeypatch.setattr(diag.Config, "epochs", property(lambda self: 3))
    args = dict(
        path=Path("configs/mnist-sp/gin_plus.json"),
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
