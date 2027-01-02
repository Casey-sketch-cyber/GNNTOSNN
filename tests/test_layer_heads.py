"""04p CPU 测试只在实验室服务器运行。"""
import torch
import pytest
from torch_geometric.nn import global_add_pool, global_mean_pool

from batch_packed import synthetic
from gin_dose import build as original
from gin_inputs import packed
from gin_learn import parameters
from gnn2snn.teachers.state import seed_all
from layer_heads import Job, initial, SEEDS, TAGS, build
from readout_model import MeanFirst


def net(tag):
    job = Job(tag, SEEDS[0])
    seed_all(job.seed)
    return build(job, job.config()).eval()


def tiny():
    return packed(synthetic(5, 43))([1, 3, 2])


def test_matrix():
    assert len(TAGS) == len(set(TAGS)) == 23
    assert len(initial(SEEDS[0])) == 23
    assert len(SEEDS) == 8
    assert parameters(net("IM")) == parameters(net("IX"))
    assert parameters(net("IM"))[0]-parameters(net("IL"))[0] == 4*147*10
    assert Job("RMa", SEEDS[0]).params.decay == pytest.approx(3.e-4)
    assert Job("GRa", SEEDS[0]).config().lr == .002
    with pytest.raises(ValueError):
        Job("RX", SEEDS[0])


@pytest.mark.parametrize("tag", TAGS)
def test_formula_reset_and_gradient(tag):
    b = tiny()
    model = net(tag)
    y = model(b)
    assert y.shape == (3, 10) and torch.equal(y, model(b))
    job = Job(tag, SEEDS[0])
    seed_all(job.seed)
    old = original(job, job.config()).eval()
    if job.family == "gin" or tag[1] == "O":
        ref = old(b)/(100 if tag in ("GI", "GZ", "GR") else 1)
    elif tag[1] == "L":
        ref = MeanFirst(old, tag[:2]).eval()(b)
    else:
        h = [old.embed(b.x)]
        for layer in old.blocks:
            h.append(layer(h[-1], b.edge_index))
        average = tag[1] in "MX"
        pool = global_mean_pool if average else global_add_pool
        if tag == "IX":
            h = [h[-1]]*5
        values = [pool(x.mean(0) if x.ndim == 3 else x, b.batch, b.num_graphs) for x in h]
        heads = list(model.heads)
        ref = sum(head(u) for u, head in zip(values, heads[1:]+heads[:1], strict=True))
        if tag[1] in "ST":
            ref = ref/100
    torch.testing.assert_close(y, ref, rtol=1e-5, atol=1e-4)
    y.sum().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_last_five_collapse_and_sum_scale():
    b = tiny()
    m = net("IX")
    last = []
    h = m.blocks[-1].register_forward_hook(lambda _, inputs, x: last.append(x))
    result = m(b)
    h.remove()
    z = global_mean_pool(last[0], b.batch, b.num_graphs).mean(0)
    expected = torch.nn.functional.linear(z, sum(t.weight for t in m.heads), sum(t.bias for t in m.heads))
    torch.testing.assert_close(result, expected)
    torch.testing.assert_close(net("IS")(b), net("IU")(b)/100)
    assert not torch.allclose(net("IM")(b), result)
