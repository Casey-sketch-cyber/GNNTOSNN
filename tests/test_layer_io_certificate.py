"""不用数据的 IO 静默条件检查。"""
import pytest
import torch

from check_layer_io import certificate
from gnn2snn.direct_train.network import Steps
from layer_heads import Job, SEEDS, build


def mock():
    return {"head.2.weight": torch.zeros(36, 73), "head.2.bias": torch.zeros(36)}


def test_io_definition_and_bound():
    job = Job("IO", SEEDS[0])
    model = build(job, job.config()).eval()
    first, second = model.head[1], model.head[3]
    assert all(isinstance(n, Steps) and n.steps == 8 and n.node.v_threshold == 4
               and n.node.v_reset is None for n in (first, second))
    assert len(model.head) == 5 and type(model.head[4]) is torch.nn.Linear
    state = mock()
    state["head.2.bias"][2] = -.0625
    state["head.2.weight"][2, :2] = torch.tensor([-.0625, .0625])
    assert certificate(state) == dict(max_abs_charge_bound=1.5, certified_silent=True)
    with torch.no_grad():
        model.head[2].weight.copy_(state["head.2.weight"])
        model.head[2].bias.copy_(state["head.2.bias"])
        x = torch.randint(2, (8, 24, 73)).float()
        y = second(model.head[2](x))
        assert y.count_nonzero() == 0
        assert torch.equal(model.head[4](y), model.head[4].bias.expand(8, 24, -1))


@pytest.mark.parametrize("bias", [.25, .5, -.75])
def test_no_certificate_without_margin(bias):
    state = mock()
    state["head.2.bias"][-1] = bias
    assert not certificate(state)["certified_silent"]


@pytest.mark.parametrize("invalid", [torch.ones(1, 73), torch.full((36, 73), float("nan"))])
def test_bad_weights(invalid):
    state = mock()
    state["head.2.weight"] = invalid
    with pytest.raises(ValueError):
        certificate(state)
