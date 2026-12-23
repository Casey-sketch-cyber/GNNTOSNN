"""任务 04a。用 CPU 合成输入检查首个脉冲前后的批归一化。"""

from contextlib import ExitStack

import pytest
import torch
from torch.nn import functional as F

from conftest import make_model, small_batch
from gnn2snn.direct_train.network import Direct, JointBN, Steps


def close(actual, expected):
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-10)


@pytest.mark.parametrize("steps", [4, 8])
@pytest.mark.parametrize("nodes", [8, 1882, 9033, 15057])
def test_constant_batch(steps, nodes):
    x = torch.randn(nodes, 7, dtype=torch.double, requires_grad=True)
    z = x.detach().clone().requires_grad_()
    single, repeated = JointBN(7).double(), JointBN(7).double()
    before = single.running_var.clone()
    # 两边比较相同的 T 份结果，损失归约也保持一致。
    a = single(x).expand(steps, -1, -1)
    b = repeated(z.expand(steps, -1, -1))
    target = torch.randn_like(a)
    F.mse_loss(a, target).backward()
    F.mse_loss(b, target).backward()
    close(a, b)
    close(single.running_mean, repeated.running_mean)
    close(x.grad, z.grad)
    close(single.weight.grad, repeated.weight.grad)
    close(single.bias.grad, repeated.bias.grad)
    retained = (1-single.momentum)*before
    ratio = (single.running_var - retained) / (repeated.running_var - retained)
    close(ratio, torch.full_like(ratio, 1 + (steps-1)/(steps*(nodes-1))))


@pytest.mark.parametrize("steps", [4, 8])
@pytest.mark.parametrize(("model", "first", "count"), [
    ("gcn", "blocks.0.bn", 4),
    ("gin", "blocks.0.mlp.1", 8),
    ("monet", "blocks.0.bn", 4),
    ("gcn_plus", "blocks.0.pre", 15),
    ("gin_plus", None, 10),
])
@torch.no_grad()
def test_bn_sequence(model, first, count, steps):
    net = Direct(make_model("cifar10-sp", model).cfg, steps=steps).double().train()
    batch = small_batch("cifar10-sp")
    spikes, constant, calls = [], [], []

    def inspect(name):
        def record(module, inputs, output):
            calls.append(name)
            x = inputs[0]
            if not spikes:
                constant.append(name)
                assert x.shape == (len(batch.x), module.num_features)
            else:
                assert x.shape == (steps, len(batch.x), module.num_features)
            rows = x.reshape(-1, module.num_features)
            expected = F.batch_norm(rows, None, None, module.weight, module.bias,
                                    training=True, eps=module.eps)
            close(output, expected.view_as(output))
            assert module.num_batches_tracked.item() == 1
        return record

    with ExitStack() as hooks:
        for name, layer in net.named_modules():
            if isinstance(layer, Steps):
                hooks.enter_context(layer.register_forward_hook(lambda *_: spikes.append(True)))
            if isinstance(layer, JointBN):
                hooks.enter_context(layer.register_forward_hook(inspect(name)))
        net(batch)
    assert spikes and constant == ([first] if first else [])
    assert len(calls) == len(set(calls)) == count
    assert set(calls) == {n for n, m in net.named_modules() if isinstance(m, torch.nn.BatchNorm1d)}
