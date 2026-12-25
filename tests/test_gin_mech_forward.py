"""04f 前向核验仅使用内存合成图和临时文件。"""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


@pytest.fixture(scope="module")
def audit():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import gin_mech_forward
        torch.set_num_threads(1)
        yield gin_mech_forward


def test_no_label_and_order(audit):
    from batch_packed import synthetic
    from gin_inputs import packed

    ds = synthetic(33, 17)
    ref = packed(ds)

    class OnlyInputs:
        x, pos, edge_index = ds._data.x, ds._data.pos, ds._data.edge_index

        @property
        def y(self):
            raise AssertionError("标签不能参与")

    unlabeled = SimpleNamespace(_data=OnlyInputs(), _indices=None,
                                slices={k: ds.slices[k] for k in ("x", "pos", "edge_index")})
    actual = list(audit.inputs(unlabeled, 16, 32))
    assert len(actual) == 2
    for i, batch in enumerate(actual):
        expected = ref(torch.arange(16*i, 16*i+16))
        assert set(vars(batch)) == {"x", "edge_index", "batch", "num_graphs"}
        assert batch.num_graphs == expected.num_graphs
        for k in ("x", "edge_index", "batch"):
            assert torch.equal(vars(batch)[k], expected[k])
    with pytest.raises(ValueError):
        list(audit.inputs(unlabeled, 16, 33))


@pytest.mark.parametrize("theta", [2., 4.])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_threshold_and_injected_differences(audit, theta, dtype):
    step = audit.Steps(8, theta, "IF").eval().to(dtype)
    exact = torch.arange(1, 9, dtype=dtype)[:, None] * theta/8
    x = torch.cat((torch.nextafter(exact, exact-1), exact, torch.nextafter(exact, exact+1)), 1)
    expected = audit.Static("grid", theta)(x)
    assert torch.equal(expected[:, 0], expected[:, 1] - .125)
    assert torch.equal(expected[:, 1], expected[:, 2])
    table = {}
    for _ in range(2):
        step.node.reset()
        observed = step(x).mean(0)
        assert torch.equal(expected, observed)
        audit.accumulate(table, "gate", x, expected, observed, theta)
    assert audit.comparison(table)["first"] is None
    observed[0, 0] += .125
    audit.accumulate(table, "mlp", x, expected, observed, theta)
    assert audit.comparison(table)["first"] == "mlp"
    assert table["mlp"]["boundary"]["min_x"] == float(exact[0, 0]-x[0, 0])
    observed[0, 1] -= .125
    audit.accumulate(table, "gate", x, expected, observed, theta)
    assert audit.comparison(table)["first"] == "gate"
    row = table["gate"]
    assert row["n"] == 72 and row["unequal"] == 2 and row["max_abs"] == .125
    assert row["boundary"]["min_bins"] == 0
    assert row["boundary"]["max_bins"] == table["mlp"]["boundary"]["min_x"]*8/theta


@pytest.mark.parametrize("family,variant,size,first,n", [
    ("gin", "grid", 128, "blocks.0.mlp.2", 8), ("plus", "rate", 16, "blocks.0.conv.gate", 21)])
def test_matched_forward(audit, family, variant, size, first, n):
    torch.manual_seed(808)
    case = audit.Case(family, variant, 801)
    state = audit.build(case, case.config()).state_dict()
    # 每张图两个点，两条有向边。复用同一批以检查状态重置。
    batch = SimpleNamespace(x=torch.randn(size*2, 5), num_graphs=size,
                            batch=torch.arange(size).repeat_interleave(2),
                            edge_index=torch.stack([torch.arange(size*2), torch.arange(size*2)^1]))
    for dtype in (torch.float32, torch.float64):
        once = audit.measure(case, state, [batch], dtype, count=size)
        twice = audit.measure(case, state, [batch]*2, dtype, count=2*size)
        assert once["max_abs"] == twice["max_abs"] and once["rms"] == twice["rms"]
        assert once["different_predictions"]*2 == twice["different_predictions"]
        assert once["same"]["first"] is None
        assert len(twice["varying_input_batches"]) == n
        for key in ("same", "cascade"):
            assert twice[key]["order"][0] == first
            assert len(twice[key]["order"]) == n
            for name, row in twice[key]["layers"].items():
                assert row["n"] == 2*once[key]["layers"][name]["n"]
                assert row["unequal"] == 2*once[key]["layers"][name]["unequal"]
        json.dumps(twice, allow_nan=False)
    bad = {**state, "unexpected": torch.zeros(2)}
    with pytest.raises(RuntimeError, match="Unexpected key"):
        audit.paired_models(case, bad, torch.float32)


def test_seal_and_weight_rejection(audit, monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="须先封存"):
        audit.bound(tmp_path, {})
    seal = tmp_path / "seal.json"
    seal.write_text("{}", encoding="utf8")
    monkeypatch.setattr(audit, "verify_anchors", lambda *a: None)
    monkeypatch.setattr(audit, "inventory", lambda *a: ({"changed": True}, {}))
    with pytest.raises(ValueError, match="封存与清单"):
        audit.bound(tmp_path, {"commit": audit.RUN})
    case = audit.Case("gin", "grid", 801)
    path = tmp_path / "models" / case.key / "best.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"frozen")
    digest = audit.sha256(path)
    assert audit.checked_weight(tmp_path, case, digest) == path
    path.write_bytes(b"changed")
    with pytest.raises(ValueError, match="权重哈希"):
        audit.checked_weight(tmp_path, case, digest)


def test_fp64_rule(audit):
    clear = dict(same={"first": None}, cascade={"first": None}, max_abs=0.)
    assert not audit.differs(clear)
    assert audit.differs(dict(clear, max_abs=1e-14))
    for field in ("same", "cascade"):
        assert audit.differs({**clear, field: {"first": "gate"}})
