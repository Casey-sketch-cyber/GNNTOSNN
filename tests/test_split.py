import pytest
import torch
from conftest import make_model, small_batch
from reference.fixed import fill

from gnn2snn.config import MODELS
from gnn2snn.convert import check_split, convergence
from gnn2snn.neurons import IntegrateAndFire

CASES = [("mnist-sp", m) for m in MODELS] + [
    ("pascalvoc-sp", "gcn_plus"), ("cifar10-sp", "gin_plus"), ("mnist-75", "gin_plus")
]


@pytest.mark.parametrize(("dataset", "name"), CASES)
def test_u6_split(dataset, name):
    model = make_model(dataset, name).double().eval()
    fill(model, lambda k: None if k.endswith("conv.eps") else k)
    report = check_split(model, small_batch(dataset))
    expected = {"gcn": 6, "gin": 8, "monet": 6, "mlp": 6, "gcn_plus": 12, "gin_plus": 20 + model.cfg.readout_layers - 1}
    assert len(report["relu_errors"]) == (28 if model.cfg.node_task else expected[name])
    assert all(err <= 1e-8 for err in report["relu_errors"])
    assert report["logit_error"] <= 1e-8
    if not model.cfg.plus and name != "mlp":
        assert len(report["dynamic_min"]) == model.cfg.layers
        assert min(report["dynamic_min"]) >= -1e-12


@pytest.mark.parametrize(("dataset", "name"), CASES)
def test_u7_convergence(dataset, name):
    model = make_model(dataset, name).double().eval()
    batch = small_batch(dataset)
    before = model(batch)
    errors = convergence(model, batch)
    assert errors[256] <= errors[64] / 4
    assert errors[1024] <= errors[256] / 4
    assert errors[1024] < 1e-3
    assert torch.equal(before, model(batch))


def test_if_half_threshold_and_subtractive_reset():
    neuron = IntegrateAndFire(torch.tensor([1.0, 2.0]))
    assert neuron.step(torch.tensor([[0.5, -2.0]])).tolist() == [[True, False]]
    assert neuron.step(torch.tensor([[2.5, 3.0]])).tolist() == [[True, True]]
    torch.testing.assert_close(neuron.voltage, torch.tensor([[1.5, 0.0]]))
    with pytest.raises(ValueError):
        IntegrateAndFire(torch.tensor([0.0]))
