"""追查同一合成批在原模块自身及不同 COO 表示中的差异，仅读人造数据。"""
import copy

import numpy as np
import torch
from torch.nn import functional as F

from countgin.base import record
from . import legacy as a
from .gate import bound, configure, environment, official, root
from .verify import reference, synthetic


class Symmetric(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, adj):
        ctx.save_for_backward(adj)
        return torch.spmm(adj, x)

    @staticmethod
    def backward(ctx, grad):
        # 仅限已核验无向且方阵对称的邻接。
        return torch.spmm(ctx.saved_tensors[0], grad.contiguous()), None


class Average(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, pool):
        ctx.save_for_backward(pool)
        return torch.spmm(pool, x)

    @staticmethod
    def backward(ctx, grad):
        pool = ctx.saved_tensors[0].coalesce()
        return grad.index_select(0, pool.indices()[0])*pool.values()[:, None], None


def custom(net, batch):
    """保留上游模块、读出顺序与五次独立 dropout 调用。"""
    h, adj, pool, _ = batch
    layers = [h]
    for linear, norm in zip(net.mlps, net.batch_norms, strict=True):
        h = F.relu(norm(linear(Symmetric.apply(h, adj))))
        layers.append(h)
    result = 0
    for x, head in zip(layers, net.linears_prediction, strict=True):
        result = result+F.dropout(head(Average.apply(x, pool)), net.final_dropout,
                                  training=net.training)
    return result


def once(ref, compute, y):
    net = copy.deepcopy(ref)
    probe = []
    def capture(mod, inp, out):
        out.register_hook(lambda grad: probe.append(grad.detach()))

    net.mlps[0].linears[1].register_forward_hook(capture)
    out = compute(net)
    loss = F.cross_entropy(out, y)
    loss.backward()
    params = [p for p in net.parameters() if p.grad is not None]
    grads = torch.cat([v.grad.ravel() for v in params])
    b = net.mlps[0].linears[1].bias.grad.detach().clone()
    a.LegacyAdam(net).step(.01)
    return dict(output=out.detach(), bias=b, upstream=probe[0], grad=grads,
                post=torch.cat([p.detach().ravel() for p in params]))


def differences(ref, got):
    delta = {k: float((got[k]-r).abs().max()) for k, r in ref.items()}
    j = int((got["bias"]-ref["bias"]).abs().argmax())
    delta.update(channel=j, left=float(ref["bias"][j]), right=float(got["bias"][j]),
                 mass=float(ref["upstream"][:, j].double().abs().sum()),
                 exceeds={k: int(((got[k]-r).abs() > (1e-5+1e-4*r.abs())).sum())
                          for k, r in ref.items()})
    return delta


def main():
    sha = bound()
    environment()
    device = configure()
    cls, util = official()
    items, arrays = synthetic(util, 5)
    model = reference(cls, 5, 0., device)
    a.init_random()
    ids = a.batch_order(np.arange(len(items)), 32)
    graphs = [items[i] for i in ids]
    packed = a.Packed(arrays, device).batch(ids)
    raw = (packed[0], model._GraphCNN__preprocess_neighbors_sumavepool(graphs),
           model._GraphCNN__preprocess_graphpool(graphs), packed[3])
    results = {}
    for kind in ("fp32", "fp64"):
        single = kind == "fp32"
        typed = lambda b: b if single else tuple(v.double() for v in b[:3])+(b[3],)
        m = model if single else copy.deepcopy(model).double()
        fixed = typed(raw)
        fast = typed(packed)
        base = (lambda net: net(graphs)) if single else (lambda net: a.forward(net, fixed))
        ref = once(m, base, raw[3])
        samples = {"repeat": base, "raw": lambda net: a.forward(net, fixed),
                   "sorted": lambda net: a.forward(net, fast),
                   "custom_raw": lambda net: custom(net, fixed),
                   "custom_sorted": lambda net: custom(net, fast)}
        for mode, run in samples.items():
            for t in range(3):
                d = differences(ref, once(m, run, raw[3]))
                key = f"{kind}-{mode}-{t}"
                results[key] = d
                print(key, *[f"{d[k]:.5g}" for k in ("output", "grad", "bias", "post", "mass")],
                      d["exceeds"]["grad"], d["exceeds"]["post"], flush=True)
    print(record(root()/"reports"/("probe-"+sha[:10]+".json"),
                 dict(commit=sha, synthetic=True, results=results)))


if __name__ == "__main__":
    main()
