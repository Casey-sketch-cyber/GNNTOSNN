import pytest
import torch
from conftest import make_model, small_batch
from gnn2snn.direct_train import TimingPrototype
from gnn2snn.direct_train.network import Direct


@pytest.mark.parametrize("name", ["gcn", "gin", "monet", "gin_plus", "gcn_plus", "mlp"])
def test_u14_16(name):
    teacher = make_model("cifar10-sp", name).double()
    net = Direct(teacher.cfg).double().eval()
    net.load_state_dict(teacher.state_dict())
    assert sum(p.numel() for p in net.parameters()) == sum(p.numel() for p in teacher.parameters())
    batch = small_batch("cifar10-sp")
    y = net(batch)
    torch.testing.assert_close(y, TimingPrototype(teacher).eval()(batch), atol=1e-10, rtol=0)
    assert torch.equal(net(batch), y)


def test_u17():
    net = Direct(make_model("mnist-sp", "gcn").cfg).double()
    batch = small_batch("mnist-sp")
    opt = torch.optim.Adam(net.parameters(), lr=.003)
    for i in range(200):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(net(batch), torch.arange(batch.num_graphs))
        if not i:
            initial = loss.item()
        loss.backward()
        assert all(torch.isfinite(p.grad).all() for p in net.parameters())
        opt.step()
    assert loss.item() < initial / 2


def test_u18_u19(tmp_path, monkeypatch):
    from test_training import toy_data
    from conftest import ROOT
    from gnn2snn.teachers import train
    calls = []
    graphs = toy_data()[:8]
    def load(root, name, split):
        calls.append(split)
        return graphs
    monkeypatch.setattr(train, "load_split", load)
    monkeypatch.setattr(train, "should_stop", lambda cfg, epoch, lr, seconds: epoch == 2)
    args = dict(config_path=ROOT / "configs/mnist-sp/gin_plus.json", data=tmp_path,
                seed=0, device=torch.device("cpu"), full=True,
                direct=dict(factor=1., threshold=.5, kind="LIF", steps=4))
    def run(name, **kw):
        return train.fit(**args, output=tmp_path/name, results=tmp_path/name/"reports", **kw)
    a = run("a", tuning=True)
    assert run("b", tuning=True, stop_after=1) is None
    b = run("b", tuning=True, resume=True)
    assert a["weights_sha256"] == b["weights_sha256"]
    assert "test" not in calls
    run("c")
    with pytest.raises(FileExistsError):
        train.fit(**args, output=tmp_path/"c", results=tmp_path/"elsewhere", resume=True)
    assert calls.count("test") == 1
