"""B 的独立稠密参考、梯度与图隔离测试，只用指定人造无向小图。"""
import numpy as np
import torch
from torch.nn import functional as F

from countgin.base import need
from . import inputs, legacy, models, operators as op
from .recipes import NETS, recipe


def artificial(sizes=(6, 5, 7, 8, 4, 10, 12, 15), seed=917):
    matrix, edges = [], []
    rng = np.random.default_rng(seed)
    begin = 0
    for i, n in enumerate(sizes):
        x = np.arange(1, n, dtype=np.int32)
        if i % 4 == 0:
            pairs = np.stack([np.zeros_like(x), x])
        elif i % 4 == 1:
            pairs = np.stack([x[:-1]-1, x[:-1]])
        elif i % 4 == 2:
            pairs = np.stack([np.r_[x-1, 0], np.r_[x, n-1]])
        else:
            pairs = np.stack([rng.integers(0, x, dtype=np.int32), x])
        pairs = pairs[:, np.lexsort((pairs[1], pairs[0]))]
        edges.append(pairs+begin)
        matrix.append(np.concatenate((pairs, pairs[::-1]), axis=1))
        begin += int(n)
    p = legacy.packed_arrays(sizes, matrix, np.arange(len(sizes)) % 2)
    p["edge"] = np.concatenate(edges, axis=1)
    p["ptr"] = np.r_[0, p["n"].cumsum()].astype(np.int32)
    p["eptr"] = np.r_[0, (p["m"]//2).cumsum()].astype(np.int32)
    p["colors"] = np.zeros((6, begin), np.int32)
    return p


def same(x, y, atol=1.e-9, rtol=1.e-8):
    torch.testing.assert_close(x, y, rtol=rtol, atol=atol)


def matrix(p, order):
    items = []
    for i in order:
        offset, end = p["eptr"][i:i+2]
        pairs = p["edge"][:, offset:end]-p["ptr"][i]
        adj = torch.zeros((int(p["n"][i]),)*2, dtype=torch.float64)
        adj[pairs[0], pairs[1]] = adj[pairs[1], pairs[0]] = 1.
        items.append(adj)
    return torch.block_diag(*items)


def compare_grad(a, b, params, rtol=1.e-7):
    same(a, b, rtol=rtol)
    grad = torch.randn_like(a)
    left = torch.autograd.grad(a, params, grad, retain_graph=True)
    right = torch.autograd.grad(b, params, grad, retain_graph=True)
    for x, y in zip(left, right, strict=True):
        same(x, y, rtol=rtol)


def test_batch():
    p = artificial()
    z = inputs.Bank(p, torch.device("cpu"))
    order = np.array([3, 1, 0, 4, 7, 3])
    b, a = z.batch(order), matrix(p, order)
    same(a.sum(1), b.deg.double())
    coords = a.nonzero().T
    same(coords[0], b.row)
    same(coords[1], b.col)
    same(b.col[b.rev], b.row)
    same(b.row[b.rev], b.col)
    same(b.y, torch.tensor(p["y"][order]))
    deg = a.sum(1)
    trans = a/deg.clamp_min(1)[:, None]
    same(b.x[:, -1], (trans@trans).diagonal().float(), atol=1.e-6)
    for i in range(len(b.x)):
        x = deg[a[i].bool()]
        target = torch.stack([x.min(), x.max(), x.mean(), x.std(unbiased=False)]) if len(x) else (
            torch.zeros(4, dtype=deg.dtype))
        same(b.x[i, -5:-1], target.log1p().float(), atol=1.e-6)
    x = torch.randn(len(a), 11, dtype=torch.float64, requires_grad=True)
    compare_grad(op.adjacent(x, b), a@x, (x,))
    group = F.one_hot(b.owner).double().T
    compare_grad(op.graph_sum(x, b), group@x, (x,))
    gcn = a+torch.eye(len(a))
    scale = gcn.sum(1).rsqrt()
    compare_grad(op.gcn(x, b), (scale[:, None]*gcn*scale[None])@x, (x,))
    compare_grad(op.send(x, b), x[b.col], (x,))
    compare_grad(op.receive(x, b), x[b.row], (x,))
    edges = torch.randn(len(b.row), 7, dtype=torch.float64, requires_grad=True)
    compare_grad(op.aggregate(edges, b), F.one_hot(b.row, len(a)).double().T@edges, (edges,))
    return len(a)


def extremes(device):
    for dtype in (torch.float32, torch.float64):
        lengths = torch.tensor([0, 3, 1, 4, 0], device=device)
        owner = torch.repeat_interleave(lengths)
        x = torch.tensor([[0., 1., 9.], [0., 1., 5.], [0., 2., 5.], [4., -2., 3.],
                          [3., 7., 2.], [1., 7., 3.], [3., 7., 3.], [2., 7., 2.]],
                         dtype=dtype, device=device, requires_grad=True)
        for mode in ("min", "max"):
            y = op.Extreme.apply(x, lengths, owner, mode)
            ref = torch.stack([getattr(torch, "a"+mode)(x[owner == i], dim=0) if i in (1, 2, 3)
                               else x.new_zeros(3) for i in range(5)])
            same(y, ref)
            for sign in (-1., 0., 1.):
                grad = torch.arange(1, 16, device=device, dtype=dtype).view(5, 3)*sign
                u = torch.autograd.grad(y, x, grad, retain_graph=True)[0]
                v = torch.autograd.grad(ref, x, grad, retain_graph=True)[0]
                same(u, v, atol=2.e-6)
                same(op.segments(u, lengths)[1:4], grad[1:4], atol=2.e-6)


def test_gat():
    p = artificial()
    idx = np.arange(5)
    b = inputs.Bank(p, "cpu").batch(idx)
    dense = matrix(p, idx)
    x = torch.randn(len(dense), 16, dtype=torch.float64, requires_grad=True)
    layer = op.Attention(16, 0.).double()
    h = layer.proj(x).view(len(x), 4, 4)
    s = (h*layer.a[0]).sum(-1)[None, :, :]
    d = (h*layer.a[1]).sum(-1)[:, None, :]
    logits = F.leaky_relu(s+d, .2)
    mask = (dense+torch.eye(len(x))).bool()
    prob = logits.masked_fill(~mask[:, :, None], -torch.inf).softmax(1)
    expected = torch.einsum("ijh,jhd->ihd", prob, h).flatten(1)+layer.bias
    compare_grad(layer(x, b), expected, (x, *layer.parameters()))


def test_attention():
    p = artificial()
    b = inputs.Bank(p, "cpu").batch(np.arange(4))
    q, k, v = [torch.randn(len(b.x), 4, 8, dtype=torch.float64, requires_grad=True)
               for _ in range(3)]
    kernel = torch.einsum("ihd,jhd->hij", F.elu(q)+1., F.elu(k)+1.)
    kernel = kernel*(b.owner[None, :] == b.owner[:, None])
    probs = kernel/kernel.sum(-1, keepdim=True).clamp_min(1.e-6)
    compare_grad(op.kernel_attention(q, k, v, b), torch.einsum("hij,jhd->ihd", probs, v),
                 (q, k, v))
    need(bool(torch.isfinite(op.kernel_attention(-q.abs()*1e6, -k.abs()*1e6, v, b)).all()),
         "接近零分母")


def test_gated():
    p, idx = artificial(), np.arange(4)
    b = inputs.Bank(p, "cpu").batch(idx)
    layer = op.Gated(16, True).double()
    x = torch.randn(len(b.x), 16, dtype=torch.float64, requires_grad=True)
    e = torch.randn(len(b.col), 16, dtype=torch.float64, requires_grad=True)
    a, m, s, t = layer.features(x).chunk(4, 1)
    gates = (layer.edge(e)+s[b.col]+t[b.row]).sigmoid()
    incidence = F.one_hot(b.row, len(b.x)).double().T
    y = a+incidence@(m[b.col]*gates)/(incidence@gates+1.e-6)
    compare_grad(layer(x, e, b)[0], y, (x, e, *layer.parameters()))

def test_recipes(cls, device):
    p = artificial()
    bank = inputs.Bank(p, device)
    baseline = inputs.AuthorBank(p, device)
    result = {}
    for name in NETS:
        rows = []
        for cell in range(8):
            legacy.init_random(11)
            cfg = recipe(name, cell)
            source = baseline if cfg.author else bank
            net = models.build(cls, "rb", cfg, 2, bank.avg_log, device)
            net.train()
            idx = np.arange(8, dtype=np.int64)
            batch = source.batch(idx)
            logits = models.forward(net, batch, cfg)
            loss = F.cross_entropy(logits, batch[-1])
            loss.backward()
            for k, w in net.named_parameters():
                if cfg.author and k == "eps":
                    need(w.grad is None, "原版 eps")
                else:
                    need(w.grad is not None and bool(torch.isfinite(w.grad).all()), name+" "+k)
            net.eval()
            with torch.no_grad():
                # 同一图单独/乱序/重复放入右侧不变，在评估状态下不能读其他图。
                all_logits = models.forward(net, batch, cfg)
                other = np.array([3, 2, 7, 0, 4, 5, 3])
                repeated = models.forward(net, source.batch(other), cfg)
                same(repeated, all_logits[other], atol=2e-5, rtol=1e-4)
                one = models.forward(net, source.batch(idx[:1]), cfg)
                same(one, all_logits[:1], atol=2e-5, rtol=1e-4)
            rows.append(sum(w.numel() for w in net.parameters() if w.grad is not None))
        result[name] = rows
        print("checked", name, flush=True)
    return result


def main():
    import os
    from countgin.base import record
    from .gate import bound, environment, official, root
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "只用服务器 CPU")
    version, env = bound(), environment()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    legacy.init_random(11)
    cls, _ = official()
    size = test_batch()
    extremes(torch.device("cpu"))
    test_gat()
    test_attention()
    test_gated()
    sizes = test_recipes(cls, torch.device("cpu"))
    print(record(root()/"reports"/("operators-"+version[:10]+".json"), dict(
        commit=version, synthetic=True, environment=env, nodes=size, parameters=sizes,
        pna_ties=True, gated=True, attention=True, gat=True, degree=True,
        graph_isolation=True)))


if __name__ == "__main__":
    main()
