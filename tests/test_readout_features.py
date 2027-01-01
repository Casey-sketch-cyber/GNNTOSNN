"""合成图上的单遍特征捕获、顺序、连续项与时间计数分解。"""
import shutil
import sys

import numpy as np
import pytest
import torch
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))

from batch_packed import synthetic
from gin_dose_data import subset
from gin_dose_train import predict
from gin_inputs import packed
from if_scale_model import Run as Old, build as old_model
from readout_edges import compile_library, library
from readout_features import extract
from readout_model import Run, build
from readout_ridge import design


CPU = torch.device("cpu")


def sample(n):
    return subset(packed(synthetic(n+2, 37)), torch.arange(2, 2+n))


@pytest.mark.parametrize("arm", ["A", "C", "P"])
def test_old_pooled(arm):
    data = sample(6)
    j = Old("gcn-"+arm, 1011)
    net = old_model(j, j.config()).eval()
    cache = extract(net, data, CPU, j.seed, "R", "old")
    np.testing.assert_array_equal(predict(net, data, CPU), cache["logits"].argmax(1) == cache["label"])
    np.testing.assert_allclose(cache["pooled"].mean(1), design(cache, "sum"), rtol=1.e-5, atol=2.e-5)
    with pytest.raises(ValueError):
        extract(net, data, CPU, j.seed, "W", "old")


def test_once_and_means(tmp_path):
    if sys.platform != "linux" or not shutil.which("g++"):
        pytest.skip("服务器 g++ 测试")
    binary = tmp_path/"events.so"
    compile_library(binary)
    routine = library(binary)
    data = sample(129)
    j = Run("IO", 0, 0, 1111)
    net = build(j, j.config()).eval()
    expected = predict(net, data, CPU)
    seen = []
    hook = net.register_forward_hook(lambda m, x, y: seen.append(x[0].num_graphs))
    cache = extract(net, data, CPU, j.seed, "R", "sync", routine, 3)
    assert seen == [128, 1] and cache["checked_error"] < 1.e-10
    np.testing.assert_array_equal(cache["counts"][:, 0, 0], data.edges.diff().numpy()*146)
    np.testing.assert_array_equal(expected, cache["logits"].argmax(1) == cache["label"])
    assert all(not m._forward_hooks for m in net.modules() if m is not net)
    hook.remove()
    val = extract(net, data, CPU, j.seed, "W", "sync", routine, 2)
    for k in ("B", "T", "sum"):
        np.testing.assert_array_equal(design(cache, k), design(val, k))
    assert "checked_error" not in val
    assert np.any(design(cache, "P") != design(val, "P"))


def test_zero_direct_and_plain():
    j = Run("IL", 20, 1, 1111)
    data = sample(5)
    model = build(j, j.config()).eval()
    got = extract(model, data, CPU, j.seed, "V", "center")
    plain = extract(model, data, CPU, j.seed, "V", "plain")
    x = data(list(range(5)))
    means = torch.stack([x.x[x.batch == i].double().mean(0) for i in range(5)])
    expected = means@model.embed.weight.detach().double().T+model.embed.bias.detach().double()
    np.testing.assert_allclose(got["m0"], expected.numpy(), rtol=2.e-6, atol=1.e-6)
    np.testing.assert_array_equal(got["logits"], plain["logits"])
    assert set(plain) == {"logits", "label"}
