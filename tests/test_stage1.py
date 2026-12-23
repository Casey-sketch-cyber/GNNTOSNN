import pytest
import torch
from conftest import make_model, small_batch
from gnn2snn.config import MODELS
from gnn2snn.convert.diagnosis import trace, simulate, quantiles, bias
from gnn2snn.metrics import output_error
from gnn2snn.neurons import IntegrateAndFire
from gnn2snn.stage1 import groups, degree, limits, edges, noise, batch_of, graphs, indices


def test_u8():
    x = torch.randn(200, 4, dtype=torch.double)
    v = torch.rand(4, dtype=torch.double)
    cell = IntegrateAndFire(v)
    n = 0
    for t in range(1, 33):
        n = n + cell.step(x).long()
        assert torch.equal(n, (t*x/v+.5).floor().clamp(0, t))


@pytest.mark.parametrize("name", MODELS)
@torch.no_grad()
def test_u9_and_prefix(name):
    net = make_model("mnist-sp", name).double().eval()
    b = small_batch("mnist-sp")
    ref, values = trace(net, b, True)
    theta = quantiles(values, None, (1.,))[1.]
    result = simulate(net, b, theta, [64, 256, 1024], True)
    errors = {t: output_error(ref, value) for t, value in result.items()}
    assert errors[256] <= errors[64] / 4
    assert errors[1024] <= errors[256] / 4
    assert errors[1024] < 1e-3
    for copy in (False, True):
        out = simulate(net, b, theta, range(1, 33), copy)
        for t in out:
            assert torch.equal(out[t], simulate(net, b, theta, [t], copy)[t])


def test_u10():
    v = {"a": torch.arange(1, 9, dtype=torch.double)[:, None]}
    q = lambda g: quantiles(v, g, (.5,))[.5]["a"]
    assert torch.equal(q(None), q(torch.zeros(8, dtype=torch.long)))
    assert q(torch.arange(4).repeat_interleave(2)).flatten().tolist() == [1.5, 3.5, 5.5, 7.5]
    b = small_batch("mnist-sp")
    g = groups(b, limits(degree(b)), 1, "train", range(b.num_graphs))
    for i in range(b.num_graphs):
        assert torch.equal(*(torch.bincount(g[k][b.batch == i]) for k in ("degree", "random")))


def test_u11():
    a, b = torch.randn(2, 20, 10, dtype=torch.double)
    assert (a - (b + bias(a, b))).mean(0).abs().max() <= 1e-10


@pytest.mark.parametrize("s", [0, 2, 4])
def test_u12(s):
    pos = torch.randint(5, (32, 2)).double()
    src, dst = edges(pos, "train", 7, s)
    assert torch.equal(torch.stack((src, dst)), edges(pos, "train", 7, s))
    for i, z in enumerate(noise(32, "train", 7)):
        k = min(20, max(0, round(8 + s*float(z))))
        nearest = sorted([j for j in range(32) if j != i], key=lambda j: (pos[i]-pos[j]).norm())
        assert src[dst == i].tolist() == nearest[:k]


def test_u13():
    with pytest.raises(ValueError):
        graphs(None, "mnist-sp", "test")
    ds = small_batch("mnist-sp").to_data_list()
    for g in ds:
        g.y = torch.tensor([1])
    assert "y" not in batch_of(ds, range(len(ds)), "cpu", torch.double)
    cal, debug = indices(5000)
    assert len(debug) == 1000 and not torch.isin(debug, torch.cat(cal)).any()


@torch.no_grad()
def test_plan():
    from gnn2snn.convert.measure import calibrate, evaluate
    net = make_model("mnist-sp", "gin").double().eval()
    b = small_batch("mnist-sp")
    ids = torch.arange(b.num_graphs)
    plan = calibrate(net, b, 0, ids, [1, 4], True, True)
    b.y = ids
    row = evaluate(net, [(ids, b)], "val", 0, plan)
    assert len(row["degree"]["channel"]) == 9
    for t in [1, 4]:
        m = row["methods"]
        assert m["channel"][t]["q"] == m["degree"][t]["q"] == m["random"][t]["q"]
        assert sum(row["parts"][t]) == pytest.approx(m["channel"][t]["error"])


def test_build_training_never_opens_test(monkeypatch, tmp_path):
    from conftest import ROOT
    from test_training import toy_data
    from gnn2snn import stage1
    from gnn2snn.teachers import train
    from gnn2snn.teachers.state import sha256
    ds = toy_data()[:8]
    calls = []
    def load(root, dataset, split):
        assert split in ("train", "val")
        calls.append(split)
        return ds
    monkeypatch.setattr(stage1, "load_split", load)
    monkeypatch.setattr(train, "load_split", load)
    monkeypatch.setattr(train, "should_stop", lambda *args: True)
    stats = {}
    for split in ("train", "val"):
        path = tmp_path / f"{split}.pt"
        torch.save((torch.cat([g.edge_index for g in ds], 1), torch.arange(9)*3), path)
        stats[split] = {"sha256": sha256(path)}
    row = train.fit(ROOT/"configs/mnist-sp/gin.json", tmp_path, tmp_path, 41,
                    torch.device("cpu"), full=True, results=tmp_path/"reports", build=stats)
    assert calls == ["train", "val"]
    assert "test_score" not in row and row["selection"] == "last"
