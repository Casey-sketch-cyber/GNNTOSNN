import json
import os
from pathlib import Path

import pytest
import torch
from conftest import ROOT, make_model, small_batch
from reference.fixed import fill, inputs
from reference.generate import PLUS_REPO, gine_reference
from torch_geometric.data import Batch, Data

from gnn2snn.config import COMBINATIONS, MODELS, Config
from gnn2snn.teachers import Teacher
from gnn2snn.teachers.layers import PlusBlock, gcn_aggregate

REFERENCE = ROOT / "tests" / "reference"
EXPECTED = {
    "mnist-sp": dict(zip(MODELS, (101365, 105434, 104049, 104044, 112450, 118870), strict=True)),
    "cifar10-sp": dict(zip(MODELS, (101657, 105654, 104229, 104380, 114215, 115330), strict=True)),
    "mnist-75": {"gcn": 101365, "gin": 105434, "gin_plus": 118870},
    "pascalvoc-sp": {"gcn_plus": 520731},
}
CASES = [(ds, model) for ds in COMBINATIONS for model in COMBINATIONS[ds]]


def test_all_configs():
    folder = ROOT / "configs"
    assert set(folder.glob("*/*.json")) == {folder / ds / f"{m}.json" for ds, m in CASES}
    assert sum(len(Config.load(p).seeds) for p in folder.glob("*/*.json")) == 64


@pytest.mark.parametrize(("dataset", "name"), CASES)
def test_u2_parameters(dataset, name):
    model = make_model(dataset, name)
    assert (model.cfg.dataset, model.cfg.model) == (dataset, name)
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == EXPECTED[dataset][name]


def assert_aligned(actual, expected):
    assert actual.dtype == expected.dtype == torch.float64
    assert actual.shape == expected.shape
    relative = ((actual - expected).norm() / expected.norm()).item()
    assert relative <= 1e-6


@pytest.mark.parametrize("name", ["gcn", "gin", "monet", "mlp"])
def test_u3_official_dgl(name):
    model = make_model("mnist-sp", name).double().eval()
    fill(model)
    oracle = json.loads((REFERENCE / "standard.json").read_text(encoding="utf-8"))
    assert oracle["dgl"] == "0.6.1"
    expected = torch.tensor(oracle["outputs"][name], dtype=torch.float64)
    assert_aligned(model(small_batch("mnist-sp")), expected)


def test_u4_official_gcn_plus_layer():
    layer = PlusBlock("gcn_plus", 60, 0.15).double().eval()
    fill(layer)
    batch = Batch.from_data_list([Data(x=x, edge_index=e) for x, e in inputs(60)])
    oracle = json.loads((REFERENCE / "plus.json").read_text(encoding="utf-8"))
    assert_aligned(
        layer(batch.x, batch.edge_index), torch.tensor(oracle["output"], dtype=torch.float64)
    )


@pytest.mark.parametrize("dataset", [ds for ds, model in CASES if model == "gin_plus"])
def test_u4_official_zero_edge_gine(dataset):
    model = make_model(dataset, "gin_plus").double().eval()
    fill(model, lambda k: None if k.endswith("conv.eps") else k)
    batch = small_batch(dataset)
    batch.x.requires_grad_()
    output = model(batch)
    output.square().sum().backward()
    oracle = json.loads((REFERENCE / "gine.json").read_text(encoding="utf-8"))
    assert oracle["commit"] == PLUS_REPO and oracle["edge_features"] == "zero"
    expected = oracle["cases"][dataset]
    assert_aligned(output, torch.tensor(expected["output"], dtype=torch.float64))
    assert_aligned(batch.x.grad, torch.tensor(expected["input_gradient"], dtype=torch.float64))
    if root := os.getenv("GNNPLUS_REPO"):
        logits, dx, grads = gine_reference(Path(root), model.cfg)
        assert torch.equal(output, logits) and torch.equal(batch.x.grad, dx)
        assert grads.keys() == dict(model.named_parameters()).keys()
        for key, param in model.named_parameters():
            assert torch.equal(param.grad, grads[key]), key


def dense_plus(model: Teacher, batch: Batch):
    # 使用稠密邻接矩阵、显式 BN、分图切片读出，不调用被测层的 forward。
    def linear(x, layer):
        return x @ layer.weight.T + layer.bias

    def normalize(x, bn):
        return (x - bn.running_mean) * bn.weight / (bn.running_var + bn.eps).sqrt() + bn.bias

    x = linear(batch.x, model.embed)
    adj = x.new_zeros((len(x), len(x)))
    for src, dst in batch.edge_index.T:
        adj[dst, src] += 1
    if model.cfg.model == "gcn_plus":
        adj.fill_diagonal_(1)
        norm = adj.sum(1).rsqrt()
        adj = adj * norm[:, None] * norm[None, :]
    for block in model.blocks:
        if model.cfg.model == "gcn_plus":
            conv = (adj @ x) @ block.conv.lin.weight.T + block.conv.bias
            message = normalize(conv, block.pre)
        else:
            gin = block.conv.conv
            assert gin.eps.item() == 0 and not gin.eps.requires_grad
            inner = linear(x + adj @ x.relu(), gin.nn[0]).relu()
            message = linear(inner, gin.nn[2])
        h = normalize(x + message.relu(), block.norm1)
        ff = linear(linear(h, block.ff[0]).relu(), block.ff[3])
        x = normalize(h + ff, block.norm2)
    if not model.cfg.node_task:
        x = torch.stack([x[batch.batch == i].mean(0) for i in range(batch.num_graphs)])
    for i in range(model.cfg.readout_layers - 1):
        x = linear(x, model.head[2 * i]).relu()
    return linear(x, model.head[-1])


@pytest.mark.parametrize(("dataset", "name"), [case for case in CASES if case[1].endswith("_plus")])
def test_u4_dense(dataset, name):
    model = make_model(dataset, name).double().eval()
    fill(model, lambda k: None if k.endswith("conv.eps") else k)
    batch = small_batch(dataset)
    assert_aligned(model(batch), dense_plus(model, batch))


@pytest.mark.parametrize("name", MODELS)
def test_u5_zero_in_degree(name):
    model = make_model("mnist-sp", name).double().eval()
    batch = small_batch("mnist-sp")
    assert not (batch.edge_index[1] == 0).any()
    if name == "gcn":
        layer = model.blocks[0].linear
        assert torch.count_nonzero(layer.bias) == 0
        with torch.no_grad():
            layer.bias.fill_(0.25)
        h = gcn_aggregate(model.embed(batch.x), batch.edge_index)
        assert torch.equal(layer(h)[0], layer.bias)
    assert torch.isfinite(model(batch)).all()


def test_directed_and_self_loop_semantics():
    x = torch.tensor([[1.0], [2.0], [3.0]])
    edges = torch.tensor([[0, 0, 2], [1, 2, 2]])
    expected = torch.tensor([[0.0], [2**-0.5], [0.5 + 3 * 2**-0.5]])
    torch.testing.assert_close(gcn_aggregate(x, edges), expected)
