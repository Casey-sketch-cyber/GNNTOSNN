"""用独立张量表达式和合成小图核对 04f 与 04g 训练前向、BN 统计和梯度。"""
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.nn import functional as F


def explicit_model(batch, weights, family, variant, running):
    """按任务书直接写出各层运算，不调用图层、JointBN 或 SpikingJelly。"""
    src, dst = batch.edge_index
    plus = family == "plus"
    migration = variant in ("anorm", "snorm")
    spike = variant in ("s", "sd10", "stemp", "spost", "sstrong", "reverse", "rate", "snodrop",
                        "head", "gate", "high", "twice", "snorm")
    threshold = 2 if plus and variant != "high" else 4
    if plus:
        probability = 0. if variant in ("anodrop", "snodrop") else .05
    else:
        probability = {"ad05": .05, "ad10": .1, "ad20": .2, "sd10": .1}.get(variant, 0.)

    def linear(x, name):
        return x @ weights[name+".weight"].T + weights[name+".bias"]

    def norm(x, name):
        values = x.reshape(-1, x.shape[-1])
        mu, var = values.mean(0), values.var(0, unbiased=False)
        old_mean, old_var = running.get(name, (0., 1.))
        running[name] = (.9*old_mean+.1*mu.detach(), .9*old_var+.1*values.detach().var(0))
        value = (x-mu) * torch.rsqrt(var+1e-5)
        if name.endswith("residual_bn"):
            return value
        return value * weights[name+".weight"] + weights[name+".bias"]

    def fire(x, site=None):
        if migration and site:
            x = norm(x, site+".before")
        if variant == "dead":
            return ((x-.5).relu()/3.5).clamp(max=1.)
        if variant in ("clip", "grid", "acap", "scale", "ascale"):
            z = x.relu()/threshold
            if variant in ("scale", "ascale"):
                return z
            z = z.clamp(max=1.)
            return z + (torch.floor(8*z)/8 - z).detach() if variant == "grid" else z
        if not spike:
            return x.relu()
        seq = x if x.ndim == 3 else x.expand(8, -1, -1)
        v, output = 0., []
        for signal in seq:
            h = v+signal
            surrogate = torch.atan(torch.pi*(h-threshold))/torch.pi
            y = (h >= threshold).to(h.dtype) + (surrogate-surrogate.detach())
            output.append(y)
            v = h-threshold*y
        y = torch.stack(output)
        return y.mean(0).expand_as(y) if variant == "rate" else y

    def drop(x):
        if not probability:
            return x
        mask = torch.ones_like(x[0] if spike else x)
        return x * F.dropout(mask, probability)

    x = linear(batch.x, "embed")
    adj = x.new_zeros(len(x), len(x))
    adj[dst, src] = 1
    if not plus:
        def readout(state, i):
            graph = torch.stack([state[..., batch.batch == j, :].sum(-2) for j in range(batch.num_graphs)], -2)
            return linear(graph, f"heads.{i}")

        out = readout(x, 0)
        for i in range(4):
            base = f"blocks.{i}."
            u = (1+weights[base+"eps"])*x + adj @ x
            u = fire(norm(linear(u, base+"mlp.0"), base+"mlp.1"))
            u = fire(norm(linear(u, base+"mlp.3"), base+"mlp.4"))
            x = x + drop(u)
            if variant in ("apost", "spost"):
                x = norm(x, base+"residual_bn")
            out = out + readout(x, i+1)
        out = out.mean(0) if spike else out
        return out/100 if variant in ("atemp", "stemp") else out

    for i in range(5):
        base = f"blocks.{i}."
        gates = x.relu() if variant == "gate" else fire(x, base+"conv.gate" if i == 0 else None)
        if variant == "twice":
            gates = gates*2
        h = linear(x + adj @ gates, base+"conv.conv.nn.0")
        h = fire(h, base+"conv.conv.nn.1")
        h = linear(h, base+"conv.conv.nn.2")
        h = norm(x + drop(fire(h, base+"act.0")), base+"norm1")
        z = fire(linear(h, base+"ff.0"), base+"ff.1")
        x = norm(h + drop(linear(drop(z), base+"ff.3")), base+"norm2")
    pooled = torch.stack([x[..., batch.batch == i, :].mean(-2) for i in range(batch.num_graphs)], -2)
    z = linear(pooled, "head.0")
    out = linear(z.relu() if variant == "head" else fire(z), "head.2")
    return out.mean(0) if spike else out


ORDINARY = ("a s ad05 ad10 ad20 sd10 reverse common acap rate atemp stemp grid clip scale "
            "ascale dead ainit apost spost astrong sstrong")
PLUS = "a s anodrop snodrop head rate grid clip scale gate twice high anorm snorm"


@pytest.mark.parametrize("threshold", [2, 4])
def test_constant_and_ordered_if(threshold):
    from gnn2snn.direct_train.network import Steps

    m = Steps(8, threshold, "IF")
    x = torch.tensor([[threshold/8-.01, threshold/8, threshold/8+.01, threshold/4, threshold]])
    for _ in range(2):
        m.node.reset()
        assert m(x).sum(0).tolist() == [[0, 1, 1, 2, 8]]
    z = torch.zeros(8, 1, 1)
    z[0], z[-1] = threshold, -threshold
    m.node.reset()
    assert m(z).sum() == 1
    m.node.reset()
    assert m(z.flip(0)).sum() == 0


@pytest.mark.parametrize("family,variant", [("gin", k) for k in ORDINARY.split()] +
                         [("plus", k) for k in PLUS.split()])
def test_manual_train_path(monkeypatch, family, variant):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from gin_mechanism import Case, build
    from gin_transfer import Transfer, add_norms, network
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(54321)
        if variant in ("anorm", "snorm"):
            job = Transfer(variant[0], 801)
            m = add_norms(network(job.base, job.config()), job)
            bn_count, params = 26, 117850
        else:
            case = Case(family, variant, 801)
            initial_rng = torch.get_rng_state()
            m = build(case, case.config())
            bn_count, params = (10, 115330) if family == "plus" else (8, 105654)
            if variant in ("apost", "spost"):
                bn_count += 4
            if variant == "ainit":
                torch.set_rng_state(initial_rng)
                base_weights = dict(network(case.base, case.config()).named_parameters())
                for name, p in m.named_parameters():
                    ref = base_weights[name]
                    assert torch.equal(p, ref/100 if name.startswith("heads.") else ref)
        m.double().train()
        # 有向边、不同图大小及孤立点，避免对称图掩盖消息方向错误。
        batch = SimpleNamespace(x=torch.randn(13, 5, dtype=torch.float64),
                                edge_index=torch.tensor([[0, 1, 2, 2, 4, 5, 6, 7, 7, 8, 9, 10, 11],
                                                         [1, 2, 0, 3, 0, 6, 7, 6, 5, 9, 8, 11, 9]]),
                                batch=torch.tensor([0]*5+[1]*3+[2]*5), num_graphs=3)
        labels = torch.tensor([1, 5, 7])
        weights, running = dict(m.named_parameters()), {}
        assert sum(p.numel() for p in weights.values()) == params
        # 连续改变输入，独立表达式每批从零电位起算。实现在批间须清空电位、保留 BN。
        for index in range(1, 4):
            if index > 1:
                batch.x = torch.randn_like(batch.x) * index - .4
            before = torch.get_rng_state()
            got = m(batch)
            after = torch.get_rng_state()
            torch.set_rng_state(before)
            ref = explicit_model(batch, weights, family, variant, running)
            assert torch.equal(torch.get_rng_state(), after)
            torch.testing.assert_close(got, ref, rtol=1e-9, atol=1e-10)
            assert len(running) == bn_count
            for name, (mu, var) in running.items():
                bn = m.get_submodule(name)
                assert bn.num_batches_tracked.item() == index
                torch.testing.assert_close(bn.running_mean, mu, rtol=1e-9, atol=1e-10)
                torch.testing.assert_close(bn.running_var, var, rtol=1e-9, atol=1e-10)
            a, b = [torch.autograd.grad(F.cross_entropy(x, labels), tuple(weights.values())) for x in (got, ref)]
            for name, real, expected in zip(weights, a, b, strict=True):
                torch.testing.assert_close(real, expected, rtol=1e-7, atol=1e-9, msg=lambda s, n=name: f"{n} {s}")
