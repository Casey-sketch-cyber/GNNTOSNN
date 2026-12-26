"""04h 的穷举、合成图、异常及结果核对。"""
import itertools
import sys

import pytest
import torch
from conftest import ROOT, small_batch

sys.path.insert(0, str(ROOT / "scripts"))
import gin_mechanism as mech
import gin_transfer as transfer
from gin_noise import Moments, P, Q, Residuals, both_views, branch_terms
from gin_noise_sources import ARMS, NODES, evidence, matrix


def synthetic_model(arm):
    case = next(job for job in matrix() if job.variant == arm)
    if isinstance(case, transfer.Transfer):
        model = transfer.add_norms(transfer.network(case.base, case.config()), case)
    else:
        model = mech.build(case, case.config())
    return model.eval(), case


def test_noise_enumeration():
    # u 是三通道八步的一个节点。对第 4 位（外层）和 3 个内层掩码精确穷举。
    u = torch.tensor([[0., 0., 1.], [1., 1., 0.], [0., 1., 1.], [1., 0., 0.],
                      [1., 0., 0.], [0., 1., 0.], [0., 0., 1.], [1., 1., 1.]],
                     dtype=torch.float64).reshape(8, 1, 3)
    w = u.new_tensor([[1.25, -2.1, 0.25]])
    y = u @ w.T + .7
    spike = u[:, :, :1]
    for src, inputs, weight in ((y, u, w), (spike, None, None)):
        exact = dict(step=0., mean=0.)
        for mask in itertools.product((0, 1), repeat=(4 if inputs is not None else 1)):
            prob = P**mask.count(0) * (1-P)**mask.count(1)
            keep = u.new_tensor(mask)/(1-P)
            inside = src if inputs is None else ((inputs*keep[:-1]) @ w.T + .7)
            err = inside*keep[-1] - src
            exact["step"] += prob*err.square().mean().item()
            exact["mean"] += prob*err.mean(0).square().mean().item()
        for view, (xx, yy, uu) in both_views(torch.zeros_like(src[0]), src, inputs, 8).items():
            t = branch_terms(xx, yy, uu, weight)
            formula = (Q*t["y2"] + t["inner"]).item()
            assert formula == pytest.approx(exact[view], abs=2e-14, rel=0.)
        assert exact["step"] > exact["mean"] > exact["step"]/8


def test_noise_batch_pool():
    x = torch.randn(33, 5, dtype=torch.float64)
    y = -x + 0.02*torch.randn_like(x)
    y[:, 2] = .5
    u = torch.randn(33, 10, dtype=torch.float64)
    w = torch.randn(5, 10, dtype=torch.float64)
    t = Moments()
    for first, end in [(0, 1), (1, 18), (18, 21), (21, 33)]:
        t.add(x[first:end], y[first:end], u[first:end], w)
    stats = t.export()
    assert stats["n"] == 33
    for key, value in branch_terms(x, y, u, w).items():
        assert stats[key] == pytest.approx(value.tolist(), abs=1e-12, rel=1e-12)
    assert stats["total"] == pytest.approx((x+y).var(0, correction=0).tolist())
    with pytest.raises(ValueError, match="空矩"):
        Moments().export()
    x[0, 0] = float("inf")
    t.add(x, y)
    with pytest.raises(ValueError, match="非有限"):
        t.export()


@pytest.mark.parametrize("arm", ARMS)
@torch.no_grad()
def test_noise_hooks(arm):
    model, case = synthetic_model(arm)
    batch = small_batch("cifar10-sp", torch.float32)
    original = {k: t.clone() for k, t in model.state_dict().items()}
    reference = model(batch)
    rng = torch.get_rng_state().clone()
    trace = Residuals(model, case.steps)
    for _ in range(2):
        assert torch.equal(model(batch), reference)
    trace.close()
    result = trace.export()
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(t, original[k]) for k, t in model.state_dict().items())
    for block in result.values():
        for site in ("norm1", "norm2"):
            values = block[site]
            assert values["step"]["n"] == batch.num_nodes*2*(case.steps or 1)
            assert values["mean"]["n"] == batch.num_nodes*2
            assert (values["step"] == values["mean"]) == (not case.steps)
    assert torch.equal(reference, model(batch))
    model.train()
    with pytest.raises(ValueError, match="评估"):
        Residuals(model, case.steps)


def test_noise_shared():
    model, _ = synthetic_model("snorm")
    drop = model.blocks[0].act[1]
    x = torch.ones(8, 100, 60)
    drop.train()
    with torch.no_grad():
        out = drop(x)
        assert torch.equal(out[0].expand_as(out), out)
        assert torch.equal(out, drop(x))
        drop.reset()
        assert not torch.equal(out, drop(x))


def test_noise_sources():
    sources = evidence()["sources"]
    assert len(sources) == 25
    assert NODES*60 == 3613980
    assert {s["arm"] for s in sources.values()} == set(ARMS)


def test_noise_training_reader(monkeypatch):
    import collect_gin_noise as collector
    from torch_geometric.data import Data

    class SyntheticDataset:
        _indices = None

        def load(self, path):
            assert path == "train_data.pt"

        def __len__(self):
            return 45000

        def __getitem__(self, idx):
            assert 0 <= idx < 512
            return Data(x=torch.full((2, 3), float(idx)), pos=torch.randn(2, 2),
                        edge_index=torch.tensor([[0, 1], [1, 0]]))

    monkeypatch.setattr(collector, "InMemoryDataset", SyntheticDataset)
    monkeypatch.setattr(collector, "NODES", 1024)
    batches, fingerprint = collector.train_batches("train_data.pt")
    assert len(fingerprint) == 64 and len(batches) == 32
    assert all(b.y is None for b in batches)
    assert torch.equal(torch.cat([b.x[::2, 0] for b in batches]), torch.arange(512.))


def test_noise_denominator():
    from report_gin_noise import channels

    h = torch.zeros(7,60, dtype=torch.float64)
    t = Moments()
    t.add(h,h)
    zeros = channels(t.export(), 7, "norm1")
    assert zeros["zero_fraction"] == zeros["zero_both"] == zeros["zero_total"] == 60
    assert zeros["share"] == zeros["unbounded"] == 0 and zeros["fraction"] is None
    a = torch.arange(7, dtype=torch.float64).view(7,1)
    t = Moments()
    t.add(a.expand_as(h), -a.expand_as(h))
    conflict = channels(t.export(), 7, "norm1")
    assert conflict["fraction"] == .5 and 0 < conflict["share"] < 1
    assert conflict["unbounded"] > 100 and conflict["zero_total"] == 60
    assert conflict["zero_both"] == 0
    invalid = t.export()
    invalid["cov2"][0] = 0.
    with pytest.raises(ValueError, match="协方差"):
        channels(invalid, 7, "norm1")


def test_noise_rules():
    import report_gin_noise as report

    scores = dict(a=.4, anorm=.1, scale=.15, s=.3, snorm=.2)
    data = {(arm,seed): {s:{v:[dict(share=z, fraction=z) for _ in range(5)]
                              for v in report.VIEWS} for s in report.SITES}
            for arm,z in scores.items() for seed in report.SEEDS}
    out = report.decide(data)
    assert out["widespread"] and out["decline"] and not out["close_common"]
    assert all(a["counterexample"] for a in out["sites"].values())
    for site in report.SITES:
        for b in data["a",805][site]["mean"]:
            b["share"] = scores["snorm"]
        data["snorm",801][site]["step"][0]["fraction"] = None
        out = report.decide(data)
        assert out["sites"][site]["conflict"] and not out["decline"]
        assert not out["widespread"]
    assert not out["close_common"]
    for site in report.SITES:
        for b in data["a", 805][site]["step"]:
            b["share"] = .1
    assert report.decide(data)["close_common"]
    for b in data["a", 805]["norm1"]["step"]:
        b["share"] = .4
    mixed = report.decide(data)
    assert mixed["sites"]["norm1"]["conflict"] and not mixed["sites"]["norm2"]["conflict"]
    assert mixed["common_sites"] == 0 and not mixed["close_common"]


def test_noise_reject_mismatch():
    from copy import deepcopy

    from collect_gin_noise import measure, reproduce

    model, case = synthetic_model("s")
    batch = small_batch("cifar10-sp", torch.float32)
    ref, _ = measure(model, case, [batch], model.state_dict())
    assert not any(reproduce(ref, ref).values())
    for what in ["count", "hist", "rms", "shape"]:
        altered = deepcopy(ref)
        first = next(iter(altered["layers"].values()))
        if what == "count":
            first["n"] -= 1
        elif what == "shape":
            altered["blocks"].pop("0")
        elif what == "hist":
            h = first["histogram"]
            h[1], h[0] = h[0], h[1]
            first["silent"] = h[0]
        else:
            first["rms"] += 1.
        with pytest.raises(ValueError):
            reproduce(altered,ref)


def test_noise_end_to_end(tmp_path, monkeypatch):
    import json
    from copy import deepcopy

    import collect_gin_noise as collector
    import report_gin_noise as report
    from gin_noise_sources import lf

    # 只模拟数据封套和合成图，不读任何权重、划分或新增统计。
    root = tmp_path/"records"
    root.mkdir()
    records = evidence()
    commit = "a"*40
    batch = small_batch("cifar10-sp", torch.float32)
    n = batch.num_nodes
    monkeypatch.setattr(report, "NODES", n)
    original = report.summarize
    monkeypatch.setattr(report, "summarize", lambda *args: original(*args,n=n))
    reg = dict(commit=commit,start_ns=1,order="b"*64,nodes=n,batches=32,
               threads=1,device="cpu",**records)
    files = {}

    def save(name, obj):
        path = root/name
        path.write_text(json.dumps(obj), encoding="utf8")
        files[name] = lf(path)

    save("registration.json", reg)
    old = {}
    for arm in ARMS:
        model, case = synthetic_model(arm)
        prev, blocks = collector.measure(model, case, [batch], model.state_dict())
        for key, ref in records["sources"].items():
            if ref["arm"] != arm:
                continue
            old[key] = deepcopy(prev)
            save(key+".json", dict(commit=commit,key=key,source=ref,order=reg["order"],
                                    previous=prev,errors=collector.reproduce(prev,prev),blocks=blocks))
    real_read = report.read

    def read(path):
        if path.parent.name == "probes":
            return dict(activities=old[path.stem])
        return real_read(path)

    monkeypatch.setattr(report, "read", read)
    save("seal.json", dict(commit=commit,files=files,done_ns=2))
    (tmp_path/"receipt.json").write_text(json.dumps(dict(commit=commit,seal=files["seal.json"])),
                                         encoding="utf8")
    approved = tmp_path/"reviewed.json"
    approved.write_text(json.dumps(dict(commit="c"*40)), encoding="utf8")
    with pytest.raises(ValueError, match="提交或封存"):
        report.compute(tmp_path, approved)
    approved.write_text(json.dumps(dict(commit=commit)), encoding="utf8")
    result = report.compute(tmp_path, approved)
    assert len(result["records"]) == 25 and "时间平均" in report.render(result)
    assert result["models"] == 25 and not result["review_time"]
    assert "超过 3,600 秒" in report.render(dict(result, review_time=True))
    path = root/(case.key+".json")
    path.write_bytes(path.read_bytes()+b" ")
    with pytest.raises(ValueError, match="封存文件变化"):
        report.compute(tmp_path, approved)
    path.unlink()
    with pytest.raises(ValueError, match="清单"):
        report.compute(tmp_path, approved)


def test_noise_reproduction_evidence(tmp_path):
    from copy import deepcopy

    from collect_gin_noise import ReproductionError, measure, verify_or_stop
    from direct_export import read

    model, case = synthetic_model("s")
    reference, _ = measure(model, case, [small_batch("cifar10-sp", torch.float32)], model.state_dict())
    observed = deepcopy(reference)
    observed["blocks"]["1"]["change"] += 1
    observed["blocks"]["4"]["input"] += 1
    next(iter(observed["layers"].values()))["rms"] = float("nan")
    with pytest.raises(ReproductionError, match="3 项"):
        verify_or_stop(tmp_path, case.key, {"seed": 801}, "a"*40, "b"*64, observed, reference)
    saved, = tmp_path.iterdir()
    assert saved.name == case.key+".failed.json"
    proof = read(saved)
    assert proof["reference"] == reference and "moments" not in proof
    assert {v["metric"] for v in proof["violations"]} == {"input", "change", "rms"}
    assert next(iter(proof["observed"]["layers"].values()))["rms"] == "nan"


@pytest.mark.parametrize(("scale", "noise"), [(50,1e-7), (100,1e-5)])
def test_noise_nearly_cancelled(scale, noise):
    from report_gin_noise import channels

    x = torch.randn(480, 60, dtype=torch.float64)*scale
    y = -x + torch.randn_like(x)*noise
    obs = Moments()
    for a,b in zip(x.split(15), y.split(15), strict=True):
        obs.add(a,b)
    result = channels(obs.export(), 480, "norm1")
    assert 0 < result["variance"] < 1e-8 and result["share"] > .999
    invalid = obs.export()
    invalid["total"][40] += .1
    with pytest.raises(ValueError, match="协方差"):
        channels(invalid, 480, "norm1")
