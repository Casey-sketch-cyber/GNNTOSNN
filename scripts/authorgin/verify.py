"""仅使用手造图，检验原模块、稀疏批运算、旧优化器和调度边界。"""
import copy
import math
import time
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch
from sklearn.model_selection import KFold
from torch import nn
from torch.nn import functional as F

from countgin.base import need, record
from . import legacy as a
from .gate import GRID, bound, configure, environment, official, root

ERRORS = {}
CHECKS = {}


def close(name, expected, observed, exact=False):
    if expected is None or observed is None:
        need(expected is observed, name)
        return
    CHECKS[name] = CHECKS.get(name, 0)+1
    if exact or not expected.is_floating_point():
        need(torch.equal(observed, expected), name)
        return
    diff = float((observed.detach()-expected.detach()).abs().max())
    ERRORS[name] = max(ERRORS.get(name, 0.), diff)
    torch.testing.assert_close(observed, expected, atol=1e-5, rtol=1e-4,
                               msg=lambda msg: name+" "+msg)


def check_splits():
    # 同大小的类可区分共用随机流与每类重新播种。
    y = np.random.RandomState(53).permutation(np.repeat(range(5), [26, 26, 22, 45, 34]))
    folds = a.legacy_folds(y)
    for k in np.unique(y):
        placed = folds[y == k]
        for i, (_, v) in enumerate(KFold(10, shuffle=True, random_state=0).split(placed)):
            need(np.array_equal(np.flatnonzero(placed == i), v), "历史分折")
    stream = np.random.RandomState(0)
    train = np.flatnonzero(folds != 3)
    a.init_random()
    for _ in range(100):
        chosen = a.batch_order(train, 128)
        need(np.array_equal(chosen, train[stream.permutation(len(train))[:128]]),
             "抽批顺序")
    for e in range(1, 351):
        divisions = sum(e >= t for t in [51, 101, 151, 201, 251, 301])
        need(a.rate(e) == .01/(2**divisions), "首降或尾轮")
    need((a.rate(50), a.rate(51)) == (.01, .005), "边界")


def slow_step(model, state, t, lr):
    with torch.no_grad():
        for name, v in model.named_parameters():
            if name == "eps":
                need(v.grad is None, "eps 必须固定")
                continue
            if name not in state:
                state[name] = torch.zeros_like(v), torch.zeros_like(v)
            m, s = state[name]
            m.mul_(.9).add_(v.grad, alpha=1-.9)
            s.mul_(.999).addcmul_(v.grad, v.grad, value=1-.999)
            alpha = lr * math.sqrt(1-.999**t)/(1-.9**t)
            v.addcdiv_(m, s.sqrt()+1e-8, value=-alpha)


def tiny_adam(device):
    p = nn.Linear(2, 3, bias=False, device=device, dtype=torch.float64)
    p.weight.data.zero_()
    opt = a.LegacyAdam(p)
    g = np.array([[1e-12, -8e-11], [1e-8, -1e-6], [-3., 0.]], np.float64)
    m, s, w = np.zeros_like(g), np.zeros_like(g), np.zeros_like(g)
    for t in range(1, 12):
        x = g*(-.7)**t
        m, s = .9*m+(1-.9)*x, .999*s+(1-.999)*x*x
        w -= .007*(m/(1-.9**t))/(np.sqrt(s/(1-.999**t))+1e-8/np.sqrt(1-.999**t))
        p.weight.grad = torch.as_tensor(x, device=device)
        opt.step(.007)
        np.testing.assert_allclose(p.weight.detach().cpu().numpy(), w, atol=1e-14, rtol=1e-13)


def synthetic(util, classes):
    items, coords = [], []
    for i in range(133):
        n = 1025 if i == 7 else 5+(i*7) % 29
        g = nx.star_graph(n-1) if i % 3 == 1 else nx.path_graph(n)
        if i % 5 == 0:
            g.add_node(n)  # 额外孤立点
        graph = util.S2VGraph(g, i % classes)
        graph.node_features = torch.ones(len(g), 1)
        arc = list(g.edges())
        graph.edge_mat = torch.tensor(arc+[(v, u) for u, v in arc]).T
        coords.append(a.pack_one(len(g), graph.edge_mat.numpy()))
        items.append(graph)
    return items, a.packed_arrays([len(x.g) for x in items], coords, [x.label for x in items])


def reference(cls, nclass, drop, device):
    def old(self):
        nn.modules.batchnorm._NormBase.reset_parameters(self)
        self.weight.data.uniform_(0, 1)
    a.init_random()
    with patch.object(nn.BatchNorm1d, "reset_parameters", old):
        result = cls(5, 2, 1, 64, nclass, drop, False, "average", "sum", device)
    return result.to(device)


def compare(cls, util, device, size, drop, classes):
    items, arrays = synthetic(util, classes)
    packed = a.Packed(arrays, device)
    model = reference(cls, classes, drop, device)
    a.init_random()
    fast = a.create(cls, classes, drop, device)
    for k, p in model.state_dict().items():
        close("initial", p, fast.state_dict()[k], True)
    opt = a.LegacyAdam(fast)
    state = {}
    for t, e in enumerate([50, 50, 51, 51], 1):
        print("batch", size, drop, classes, t, "previous max", max(ERRORS.values(), default=0.), flush=True)
        ids = a.batch_order(np.arange(len(items)), size)
        small = [items[i] for i in ids]
        batch = packed.batch(ids)
        eye = model._GraphCNN__preprocess_neighbors_sumavepool(small).coalesce()
        mean = model._GraphCNN__preprocess_graphpool(small).coalesce()
        for kind, left, right in [("adj", eye, batch[1]), ("pool", mean, batch[2])]:
            close(kind, left.indices(), right.indices(), True)
            close(kind, left.values(), right.values(), True)
        labels = torch.tensor([g.label for g in small], device=device)
        close("labels", labels, batch[3])
        model.zero_grad(set_to_none=True)
        fast.zero_grad(set_to_none=True)
        rng = torch.cuda.get_rng_state()
        p = model(small)
        p_rng = torch.cuda.get_rng_state()
        torch.cuda.set_rng_state(rng)
        q = a.forward(fast, batch)
        close("dropout-stream", p_rng, torch.cuda.get_rng_state(), True)
        close("train", p, q)
        lp, lq = F.cross_entropy(p, labels), F.cross_entropy(q, labels)
        close("loss", lp, lq)
        lp.backward()
        lq.backward()
        for (k, v), (j, w) in zip(model.named_parameters(), fast.named_parameters(), strict=True):
            need(k == j, "顺序")
            close("grad-"+k, v.grad, w.grad)
        slow_step(model, state, t, .01 if e == 50 else .005)
        opt.step(a.rate(e))
        for k, v in model.state_dict().items():
            close("update-"+k, v, fast.state_dict()[k])

    with torch.no_grad():
        before = copy.deepcopy(model.state_dict())
        rng, cpu, cuda = np.random.get_state(), torch.get_rng_state(), torch.cuda.get_rng_state()
        model.eval()
        fast.eval()
        # 按作者的 eval 顺序模拟训练集评分，再重算验证输出。
        for i in range(0, len(items), 64):
            model(items[i:i+64])
        p = torch.cat([model(items[i:i+64]) for i in range(0, len(items), 64)])
        for k, value in before.items():
            close("evaluation-buffers", value, model.state_dict()[k], True)
        close("eval-cpu", cpu, torch.get_rng_state(), True)
        close("eval-gpu", cuda, torch.cuda.get_rng_state(), True)
        need(all(np.array_equal(x, y) for x, y in zip(rng, np.random.get_state(), strict=True)),
             "评估改变随机流")
        batches = packed.evaluation(np.arange(len(items)))
        q = torch.cat([a.forward(fast, b) for b in batches])
        close("evaluation", p, q)
        correct, loss, finite = a.validate(fast, batches)
        y = torch.tensor(arrays["y"], device=device)
        close("accuracy", (p.argmax(1) == y).sum(), correct, True)
        close("evaluation-loss", F.cross_entropy(p, y), loss)
        need(bool(finite), "验证数值")


def timing(cls, device, size):
    # 只用人造稀疏图，预估吞吐，不能用此处的随机分类分数作结论。
    n = 510
    path = np.stack([np.arange(1, n), np.arange(n-1)])
    star = np.stack([np.arange(1, n), np.zeros(n-1, int)])
    coords = [a.pack_one(n, np.concatenate([x, x[::-1]], 1)) for x in [path, star]]
    data = a.packed_arrays([n]*256, coords*128, np.arange(256) % 5)
    ds = a.Packed(data, device)
    a.init_random()
    net = a.create(cls, 5, .5, device)
    opt = a.LegacyAdam(net)
    torch.cuda.reset_peak_memory_stats()
    for step in range(120):
        if step == 20:
            torch.cuda.synchronize()
            start = time.monotonic()
        b = ds.batch(a.batch_order(np.arange(256), size))
        net.zero_grad(set_to_none=True)
        loss = F.cross_entropy(a.forward(net, b), b[-1])
        loss.backward()
        opt.step(.01)
    torch.cuda.synchronize()
    need(bool(torch.isfinite(loss)), "压力测试")
    return dict(seconds100=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())


def main():
    sha = bound()
    env = environment(True)
    device = configure()
    cls, util = official()
    check_splits()
    tiny_adam(device)
    for i, (size, drop) in enumerate(GRID):
        compare(cls, util, device, size, drop, 2 if i % 3 else 5)
        print("matched", size, drop, flush=True)
    speed = {str(size): timing(cls, device, size) for size in (32, 128)}
    print("maximum", max(ERRORS.values()), "timing", speed, flush=True)
    print(record(root()/"reports"/("parity-"+sha[:10]+".json"), dict(
        commit=sha, environment=env, checks=CHECKS, maximum_absolute_errors=ERRORS,
        synthetic=speed, device=torch.cuda.get_device_name(), old_adam_double=True,
        folds=True, sampling=True, schedule=True)))


if __name__ == "__main__":
    main()
