"""04i · 只读封存摘要与合成图，禁止在此读取真实图或服务器模型。"""
import copy
import itertools
import sys

import numpy as np
import pytest
import torch
from conftest import ROOT, small_batch

sys.path.insert(0, str(ROOT/"scripts"))
import collect_gin_spatial as runner
import gin_mechanism as mech
import gin_transfer as transfer
from direct_export import read
from gin_noise_sources import F, G
from gin_spatial import Spatial, locations, per_graph, slices
from gin_spatial_sources import evidence, matrix
from report_gin_spatial import PAIRS, contrast, decide, summarize


def test_directed_ratio():
    x = np.array([[3., 0., 1.], [0., 0., 1.], [1., 0., 1.], [9., 0., 1.]])
    src, dst = np.array([[2, 2, 2, 1], [0, 1, 0, 3]])
    denom = np.mean([(a[0]-b[0])**2 for a, b in itertools.permutations(x, 2)])
    expected = (4+1+4+81)/4/denom
    for scale in (1., -1., 1e-15, 1e14):
        mu, v, active, r = per_graph(x*scale, src, dst)
        assert active.tolist() == [[True, False, False]]
        assert r[0] == pytest.approx([expected, 0., 0.])
        assert 8*v[0, 0]/3 == pytest.approx(denom*scale**2)
    # 打乱节点的理论均值为一，重复有向记录不丢弃。
    perm = [per_graph(x[list(p)], src, dst)[3][0, 0] for p in itertools.permutations(range(4))]
    assert np.mean(perm) == pytest.approx(1.)
    assert max(perm) > 1


def test_near_constant_and_temporal():
    x = np.array([[1e12, 1e12], [1e12+1e5, 1e12+1e7]])
    assert per_graph(x, [0], [1])[2].tolist() == [[False, True]]
    with pytest.raises(ValueError):
        per_graph(x*np.inf, [0], [1])
    parts = slices(np.array([0, 2, 5]), np.array([[2, 0, 4], [4, 1, 3]]))
    z = np.array([[1.], [-1.], [2.], [0.], [4.]])
    buf = Spatial(8, 1)
    buf.add(np.stack([z, -z]*4), parts)
    raw = buf.finish()
    res = summarize(raw, 8, 1, 2, 5)
    assert res["main"] == dict(r=0, positive=None, coverage=0, w=0, b=0,
                               missing=2, share=None, undefined=1)
    assert res["step"]["w"] == pytest.approx((1+8/3)/2)
    assert res["step"]["b"] == pytest.approx(1.)
    assert res["step"]["share"] == pytest.approx(11/17)
    assert res["step"]["r"] == pytest.approx((1 + 10/8)/2)
    raw["rows"][1]["r"][0] = float("nan")
    with pytest.raises(ValueError):
        summarize(raw, 8, 1, 2, 5)


def test_graph_equal_weight():
    x = np.array([[1., 0.], [-1., 0.], [2., 2.], [0., 0.], [4., 4.]])
    buf = Spatial(0, 2)
    buf.add(x, slices(np.array([0, 2, 5]), np.array([[2, 0, 4], [4, 1, 3]])))
    res = summarize(buf.finish(), 0, 2, 2, 5)
    assert res["main"] == res["step"]
    assert res["main"]["r"] == pytest.approx((.5+10/8)/2)
    assert res["main"]["positive"] == pytest.approx((1+10/8)/2)
    assert res["main"]["coverage"] == .75
    assert res["main"]["share"] == pytest.approx((11/17+4/7)/2)


@pytest.mark.parametrize("ptr,edges", [
    ([0, 1], [[0], [0]]), ([0, 2], [[0], [0]]), ([0, 2], [[], []]),
    ([0, 2, 4], [[0], [1]]), ([0, 2, 4], [[0, 1, 2], [1, 2, 3]]),
    ([0, 2], [[0], [2]]), ([0, 2], [[-1], [0]])])
def test_illegal_edges(ptr, edges):
    with pytest.raises(ValueError):
        slices(np.array(ptr), np.array(edges, dtype=int))


@pytest.mark.parametrize("case", [j for j in matrix() if j.seed == 801], ids=lambda j: j.key)
@torch.no_grad()
def test_no_forward_change(case):
    batch = small_batch("cifar10-sp", torch.float32)
    batch.edge_index = batch.edge_index[:, batch.edge_index[0] != batch.edge_index[1]]
    if isinstance(case, transfer.Transfer):
        model = transfer.add_norms(transfer.network(case.base, case.config()), case)
    else:
        model = mech.build(case, case.config())
    model.eval()
    state = copy.deepcopy(model.state_dict())
    expected = model(batch)
    outputs, before = [], []
    h = model.register_forward_hook(lambda m, x, y: outputs.append(y.clone()))
    pre = model.blocks[-1].register_forward_pre_hook(lambda m, x: before.append(x[0].clone()))
    old, values = runner.measure(model, case, [batch, batch], state)
    h.remove()
    pre.remove()
    assert all(torch.equal(y, expected) for y in outputs) and len(outputs) == 2
    assert len(old["layers"]) == (8 if case.family == "gin" else 21)
    assert not any(runner.reproduce(old, old, case.family).values())
    assert set(values) == set(locations(case.family))
    assert all(x["graphs"] == 6 and x["nodes"] == 26 for x in values.values())
    ref = Spatial(case.steps, case.config().width)
    for x in before:
        ref.add(x.numpy(), slices(batch.ptr.numpy(), batch.edge_index.numpy()))
    assert ref.finish() == values[locations(case.family)[-3]]
    if case.family == "gin":
        assert values["sent"] == ref.finish()
    if case.variant == "ad10":
        assert not any(m.training for m in model.modules() if isinstance(m, mech.BranchDropout))
    if case.variant == "grid":
        assert all(len(t["histogram"]) == 9 for t in old["layers"].values())


def test_spatial_evidence():
    meta = evidence()
    assert len(meta["sources"]) == 61
    for job in matrix():
        ref = G if job.variant.endswith("norm") else F
        old = read(ref/"probes"/(job.key+".json"))["activities"]
        assert not any(runner.reproduce(old, old, job.family).values())
        bad = copy.deepcopy(old)
        next(iter(bad["layers"].values()))["mean"] += 1.
        with pytest.raises(runner.ReproductionError):
            runner.reproduce(bad, old, job.family)


def test_three_outcomes():
    scores = dict(a=4, ad10=6, reverse=7, common=0, s=1, grid=0, snorm=2, anorm=1, scale=0)

    def val(x):
        return dict(main=dict(r=x, w=1, positive=x), step=dict(r=x))

    data = {(j.family, j.variant, j.seed): {"embed": val(0), locations(j.family)[-3]: val(scores[j.variant])}
            for j in matrix()}
    assert decide(data)["status"] == "统一预测暂未被推翻"
    data["gin", "reverse", 801]["embed"]["main"]["positive"] = None
    assert decide(data)["status"] == "未定"
    for seed in range(801, 807):
        data["gin", "reverse", seed]["block3"] = val(2)
    assert decide(data)["status"] == "否决统一预测"
    data["gin", "reverse", 801]["block3"]["step"]["r"] = 4
    assert not contrast(data, *PAIRS[0])["reverse"]
    assert decide(data)["status"] == "未定"
