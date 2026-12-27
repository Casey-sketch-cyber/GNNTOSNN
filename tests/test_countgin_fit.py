"""只在合成图上核对前向、反向、置换、孤立点及训练重载。"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from countgin.batch import Bank
from countgin.classic import fit_classic, matrices, predict, reload_model
from countgin.features import kernel_library, kernels, statistics
from countgin.learn import fit_net, forward, init_model, reload_net, select
from countgin.network import adjacent, global_degree, mean_adjacent, multi, pool
from countgin.spec import CLASSIC, FACTOR, NETS
from countgin.synthetic import synthetic

DEV = "cuda" if torch.cuda.is_available() else "cpu"


def toy():
    # 单点、边、三角、路径、两组三角中的一个断开点
    e = np.array([[1, 3, 3, 4, 6, 7, 8, 10, 10, 11], [2, 4, 5, 5, 7, 8, 9, 11, 12, 12]], np.int32)
    return {"ptr": np.array([0, 1, 3, 6, 10, 14]), "eptr": np.array([0, 0, 1, 4, 7, 10]),
            "colors": np.zeros((6, 14), np.int32), "edge": e, "swap": e.copy(),
            "y": np.array([1, 0, 1, 0, 1])}


def test_adjacency_dense_gradients():
    p = toy()
    bank = Bank(p, "rb", DEV)
    b = bank.batch(np.arange(bank.count), True, False)
    a = torch.zeros((14, 14), dtype=torch.double, device=DEV)
    a[p["edge"][0], p["edge"][1]] = 1
    a = a+a.T
    o = torch.nn.functional.one_hot(b.membership).double()
    x = torch.randn((14, 5), dtype=torch.double, device=DEV, requires_grad=True)
    dense_g = (o*b.degree/b.total.T.clamp_min(1)) @ (o*b.degree).T
    for actual, expected in ((adjacent(x, b), a@x),
                             (mean_adjacent(x, b), (a@x)/b.degree.clamp_min(1)),
                             (pool(x, b), o.T@x),
                             (global_degree(x, b), dense_g@x)):
        torch.testing.assert_close(actual, expected)
        w = torch.randn_like(actual)
        torch.testing.assert_close(torch.autograd.grad((w*actual).sum(), x)[0],
                                   torch.autograd.grad((w*expected).sum(), x)[0])
    torch.testing.assert_close(pool(adjacent(x, b), b), pool(global_degree(x, b), b))
    assert torch.equal(adjacent(torch.ones_like(x), b), global_degree(torch.ones_like(x), b))
    result = multi(x, b, bank.degree_mean)
    assert torch.isfinite(result).all() and torch.count_nonzero(result[b.degree[:, 0] == 0]) == 0
    assert torch.isfinite(torch.autograd.grad(result.sum(), x)[0]).all()
    one = bank.batch(np.array([0]), True, True)
    assert not torch.count_nonzero(multi(one.h, one, bank.degree_mean))
    assert torch.equal(global_degree(one.h, one), torch.zeros_like(one.h))
    assert all(np.isfinite(z).all() for z in statistics(p).values())


def test_pairing_and_collapse():
    bank = Bank(toy(), "rb", DEV)
    assert len({init_model("rb", m, 0, 5210, bank.width, bank.degree_mean)[1]
                for m in FACTOR+("switch", "broadcast")}) == 1
    b = bank.batch(np.arange(5), False, False)
    pooled = mean_adjacent(b.h, b)
    assert torch.equal(pooled[b.degree[:, 0] == 0], torch.zeros((2, bank.width), device=DEV))
    assert torch.equal(pooled[1:13], b.h[1:13])
    net = init_model("rb", "mean", 0, 5211, bank.width, bank.degree_mean)[0].to(DEV)
    out = forward(net, bank)
    torch.testing.assert_close(out[1:4], out[1].expand(3, -1), rtol=0., atol=1e-6)
    assert not torch.equal(out[4], out[1])
    net.read_sum = True
    assert not torch.equal(forward(net, bank)[1], forward(net, bank)[3])


@pytest.mark.parametrize("method", NETS)
def test_batch_and_fit(method, tmp_path):
    p = synthetic("n1", 29, 10, 73)
    v = synthetic("n1", 13, 10, 74)
    train, valid = Bank(p, "n1", DEV), Bank(v, "n1", DEV)
    path = tmp_path/"state.pt"
    t = fit_net("n1", method, 3, 5211, train, valid, path, epochs=3, patience=2)
    assert 1 <= t["chosen"] <= len(t["val"]) <= 3 and t["parameters"] > 0
    net = reload_net(path, t, "n1", valid)
    ref = forward(net, valid)
    order = np.random.default_rng(7001).permutation(valid.count)
    with torch.no_grad():
        shuffled = net(valid.batch(order, net.with_d, net.switched))
        expected = ref[torch.from_numpy(order).to(DEV)]
        torch.testing.assert_close(shuffled, expected, atol=3e-5, rtol=1.e-5)
        assert torch.equal(shuffled.argmax(1), expected.argmax(1))
        # 多种长度及孤立点，改乘法与邻居的次序不能产生非有限值。
        z = Bank(toy(), "n1", DEV)
        assert torch.isfinite(forward(net, z)).all()


def test_evaluation_order_and_restore(monkeypatch):
    data = synthetic("n1", 211, 10, 7510)
    bank = Bank(data, "n1", DEV)
    net = init_model("n1", "gind", 0, 5212, bank.width, bank.degree_mean)[0].to(DEV)
    ordered, original = [], bank.batches

    def observed(order, with_d, switched):
        ordered.append(order.copy())
        yield from original(order, with_d, switched)

    monkeypatch.setattr(bank, "batches", observed)
    once = forward(net, bank)
    again = forward(net, bank)
    expected = np.random.default_rng(5204).permutation(bank.count)
    assert len(ordered) == 2 and not np.array_equal(expected, np.arange(bank.count))
    assert all(np.array_equal(a, expected) for a in ordered)
    assert np.array_equal(np.sort(expected), np.arange(bank.count))
    assert torch.equal(once, again)
    with torch.no_grad():
        raw = torch.cat([net(b) for b in original(expected, net.with_d, net.switched)])
    assert torch.equal(once[torch.from_numpy(expected).to(DEV)], raw)


def test_stop_ties():
    trials = [{"config": i, "val": [[n, loss]], "chosen": 1} for i, (n, loss) in
              enumerate(((2, .2), (3, .9), (3, .4), (3, .4)))]
    assert select(trials) == 2
    for t in trials:
        t["val"][0][1] = None
    assert select(trials) == 1


def exact(x, y, kind):
    def features(t):
        ptr = t["ptr"]
        return [Counter((r, int(c)) for r in range(5) for c in t["colors"][r, a:b])
                for a, b in zip(ptr[:-1], ptr[1:], strict=True)]

    def dot(left, right):
        if kind == "wl":
            return sum(left[h]*right[h] for h in left)
        return sum((left & right).values())

    return np.array([[dot(a, b)/np.sqrt(dot(a, a)*dot(b, b)) for b in features(y)]
                     for a in features(x)])


def test_kernel_dictionary(tmp_path):
    lib = kernel_library(tmp_path)
    a, b = synthetic("n1", 11, 8, 700), synthetic("n1", 9, 8, 709)
    b["colors"][4, :4] = 97
    ca, cb = ({k: v.copy() for k, v in p.items()} for p in (a, b))
    ans = kernels(lib, a, b)
    alt = kernels(lib, a, b, False)
    for k in ("wl", "oa"):
        assert np.array_equal(ans[k][0], exact(ca, ca, k))
        assert np.array_equal(ans[k][1], exact(cb, ca, k))
        assert np.array_equal(ans[k][1], alt[k][1])
    rng = np.random.default_rng(900)
    for level in range(6):
        perm = rng.permutation(100)
        for item in (a, b):
            item["colors"][level] = perm[item["colors"][level]]
    shuf = kernels(lib, a, b)
    for k in ("wl", "oa"):
        assert all(np.array_equal(e, f) for e, f in zip(ans[k], shuf[k], strict=True))


@pytest.mark.parametrize("key", ("rb", "r5"))
def test_non_neural(key, tmp_path):
    lib = kernel_library(tmp_path)
    a, b = synthetic(key, 101, 14, 802), synthetic(key, 37, 14, 907)
    seq = np.random.default_rng(121).permutation(37)
    seen = []
    for name, xt, xv in matrices(lib, a, b, True):
        seen.append(name)
        trials = []
        for j in range(4):
            path = tmp_path/f"{name}-{j}.bin"
            t = fit_classic(name, xt, a["y"], xv, b["y"], j, path)
            trials.append(t)
            saved = reload_model(path, t["hash"])
            assert np.array_equal(predict(saved, xv)[seq], predict(saved, xv[seq]))
        assert select(trials) in range(4)
    assert set(seen) == set(CLASSIC)
