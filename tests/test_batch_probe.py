"""04c 只对合成分类图验证供图、更新和记录完整性。"""
import copy
from itertools import permutations
from pathlib import Path

import pytest
import torch
from torch_geometric.data import Batch

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def api(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    import batch_packed as pack
    import batch_parity as parity
    import batch_probe as probe
    return pack, parity, probe


@pytest.mark.parametrize("ids", [[0], [1], [2, 1, 0, 3, 2], [3, 0, 0, 1], [3, 1, 2, 0]])
def test_packed_repeated_zero_and_isolated(api, ids):
    pack, parity, _ = api
    original, features, packed = parity.variants(pack.synthetic(4, 13))
    assert original[0].edge_index.shape == (2, 0)
    assert original[1].edge_index.max() == original[1].num_nodes-2
    before = packed.edge.clone()
    expected = Batch.from_data_list([original[k] for k in ids])
    actual = packed(ids)
    pack.equal_inputs(expected, Batch.from_data_list([features[k] for k in ids]))
    pack.equal_inputs(expected, actual)
    assert torch.equal(before, packed.edge)
    assert torch.equal(actual.ptr.diff(), torch.bincount(actual.batch))
    src, dst = actual.edge_index
    assert torch.equal(actual.batch[src], actual.batch[dst])
    assert actual.y.tolist() == [original[k].y.item() for k in ids]
    assert len(actual.ptr) == len(ids)+1
    assert pack.tensor_bytes(packed) <= pack.tensor_bytes(features)


def test_guard_inputs_and_detect_changes(api):
    pack, parity, _ = api
    with pytest.raises(ValueError, match="至少"):
        pack.synthetic(2, 7)
    raw, prepared, packed = parity.variants(pack.synthetic(4, 7))
    with pytest.raises(ValueError, match="合并特征"):
        pack.Packed.from_dataset(raw)
    with pytest.raises(ValueError, match="合并特征"):
        pack.Packed.from_dataset(prepared[1:])
    with pytest.raises(ValueError, match="空批次"):
        packed([])
    with pytest.raises(ValueError, match="图编号"):
        packed([1.5])
    with pytest.raises(IndexError):
        packed([4])
    a = packed([2, 1])
    with pytest.raises(ValueError, match="图数"):
        pack.equal_inputs(a, packed([2]))
    for key in pack.FIELDS:
        bad = a.clone()
        bad[key].view(-1)[0] += 1
        with pytest.raises(ValueError, match=key):
            pack.equal_inputs(a, bad)
    for value in (a.x.double(), a.x.flatten()):
        bad = a.clone()
        bad.x = value
        with pytest.raises(ValueError, match="x"):
            pack.equal_inputs(a, bad)
    prepared.slices["x"][-1] -= 1
    with pytest.raises(ValueError, match="图边界"):
        pack.Packed.from_dataset(prepared)


def test_checks_random_stream_and_restore(api, monkeypatch):
    pack, parity, _ = api
    for n in (32, 35):
        rows = parity.check_epochs(n, 7)["epochs"]
        assert [v["runs"] for v in rows] == [2, 2, 3, 3]
        assert [v["tail"] for v in rows] == [n % 16 or 16]*4
        assert all(r["global_val"] == t["global_train"] for r, t in zip(rows, rows[1:]))
        assert len({r["sampler"] for r in rows}) == len({r["order"] for r in rows}) == 4
    original = pack.Packed.__call__

    def extra_draw(self, ids):
        torch.rand(1)
        return original(self, ids)

    monkeypatch.setattr(pack.Packed, "__call__", extra_draw)
    with pytest.raises(ValueError, match="全局随机状态"):
        parity.check_epochs(35, 7)


def test_gradient_finite_and_equal(api):
    _, parity, _ = api
    for a, b in ((torch.tensor([float("inf")]),)*2,
                 (torch.tensor(1.), torch.tensor(1.+1e-5))):
        with pytest.raises(ValueError, match="错误"):
            parity.identical(a, b, "错误")


def test_probe_and_record_checks(api, monkeypatch):
    pack, parity, probe = api
    monkeypatch.setattr(probe, "N", 35)
    monkeypatch.setattr(probe, "SIZES", (32, 35))
    b = probe.bench(35, 7)
    assert [tuple(r["order"]) for r in b["repeat"]] == list(permutations(pack.MODES))
    assert b["shape"]["batches"] == 3 and b["shape"]["tail"] == 3
    rows = [parity.check_updates(m, drop, 7)
            for m in ("gcn_plus", "gin_plus") for drop in (False, True)]
    assert all(row["equal"] and row["gradients"] == 66 and row["updates"] == 6 for row in rows)
    record = dict(seed=7, batch_size=16, workers=0, plan=probe.PLAN, probe=b, updates=rows,
                  runtime=dict(cpu="test", threads=1, omp="1", mkl="1", cuda_visible="",
                               commit="a"*40, versions=probe.versions()),
                  equivalence=[parity.check_epochs(n, 7) for n in probe.SIZES])
    probe.check(record)
    for path, value in [
        (("runtime", "threads"), 2), (("equivalence", 0, "epochs", 2, "restored"), False),
        (("equivalence", 1, "epochs", 0, "global_val"), "f"*64),
        (("updates", 2, "maximum_absolute_error"), 1e-30),
        (("probe", "repeat", 0, "seconds", "packed"), 0.),
        (("probe", "stats", "packed", "ratio"), 0.),
        (("probe", "breakdown_seconds", "original", "fetch"), -1.),
        (("probe", "gpu_seconds"), 0.), (("probe", "repeat", 2, "order"), []),
    ]:
        corrupted = copy.deepcopy(record)
        target = corrupted
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value
        with pytest.raises(ValueError):
            probe.check(corrupted)


@pytest.mark.parametrize("model", ["gcn_plus", "gin_plus"])
def test_full_rate_updates_are_observable(api, model, monkeypatch):
    """另测正常步长，避免三次微小的预热更新掩盖参数差异。"""
    _, parity, _ = api
    original = parity.optimization
    copies = []

    def full_rate(network, cfg):
        opt, scheduler = original(network, cfg)
        assert cfg.lr == .001
        for group in opt.param_groups:
            assert group["lr"] == pytest.approx(1e-9, rel=1e-12, abs=0.)
            group["lr"] = cfg.lr
        copies.append([(p, p.detach().clone()) for p in network.parameters()])
        return opt, scheduler

    monkeypatch.setattr(parity, "optimization", full_rate)
    row = parity.check_updates(model, True, 7)
    assert row["equal"] and row["dropout"] == .05 and row["gradients"] == 66
    assert len(copies) == 3
    for pairs in copies:
        assert max((p.detach()-before).abs().max().item() for p, before in pairs) > .0001
