"""多层读出的数值、判据和防漏测校验。测试样本全部合成。"""
import numpy as np
import pytest
import torch

from gin_mech_probe import packed_bits
from layer_check import verify
from layer_heads import Job, SEEDS, TAGS, build
from layer_results import archive, archived, compatible, diagnostic
from layer_stats import ALL, MAIN, decide, evaluate, joint
from report_layer_heads import profiles, runs, tables


def sample():
    rg = np.random.default_rng(453)
    hits = {a: (rg.random((8, 5000)) < (.70 if a == "IM" else .55)).astype("uint8") for a in TAGS}
    tr = {a: np.full(8, 36000, dtype=int) for a in TAGS}
    return hits, tr


def rows(hits, tr):
    result = {}
    for a in TAGS:
        js = Job(a, 1211)
        net = build(js, js.config())
        d = diagnostic(net.state_dict(), a)
        for i, s in enumerate(SEEDS):
            key = Job(a, s).key
            result[key] = dict(training=dict(job=dict(tag=a), epochs=128, card=i % 2,
                                             parameters=100, elapsed_seconds=60.),
                               reload=dict(bitmap=packed_bits(hits[a][i]), val=int(hits[a][i].sum()),
                                           train=int(tr[a][i]), epoch=15, weights="a"*64),
                               diagnostic=dict(initial=d, selected=d))
    return result


def test_scope():
    assert len(ALL) == len(set(ALL))
    assert MAIN == ("IM IL", "IM IX", "IM IL RM RL", "IM IL ZM ZL")
    assert all(f"{a} {b}" in ALL for a in ("IT", "IS")
               for b in ("ROa", "RLa", "RMa", "RSa", "RT", "Z"+a[1]))


def test_integration(tmp_path):
    hits, train = sample()
    report = evaluate(hits, train, 64)
    data = rows(hits, train)
    path = tmp_path/"rows.json.gz"
    archive(path, data)
    assert archived(path) == data
    with pytest.raises(FileExistsError):
        archive(path, data)
    assert report["multilayer"] == report["interaction"] == "positive"
    assert verify(data, report)["runs"] == 184
    assert "IM−IL" in tables(data, report)
    assert "|GI|" in profiles(data)
    assert runs(data).count("|1211|") == 23
    report["comparisons"]["IM IL"]["delta"] += .0025
    with pytest.raises(AssertionError):
        verify(data, report)


def test_same_inputs_and_flags():
    hits, tr = sample()
    hits["IX"] = hits["IM"].copy()
    out = evaluate(hits, tr, 32)
    assert out["multilayer"] == "unclear"
    assert out["comparisons"]["IM IX"]["crossed"]["adjusted"] == [0, 0]
    assert out["comparisons"]["IM IX"]["guarded"]["delta"] == [-.04, .04]
    tr["IX"][:] = 9000
    tr["IO"][:] = 30000
    hits["IO"][:] = 0
    out = evaluate(hits, tr, 32)
    assert out["arms"]["IX"]["flag"] == ["low"]
    assert out["arms"]["IO"]["flag"] == ["below_L"]
    assert out["comparisons"]["IM IO"]["verdict"] == "descriptive"
    hits["IM"][1, 10] = 2
    with pytest.raises(ValueError):
        evaluate(hits, tr, 32)


@pytest.mark.parametrize("lo,hi,v,flag,expected", [
    (1, 1, .05, [], "positive"), (1, 1.2, 0, [], "unclear"),
    (.99, 1.05, .9, [], "unclear"), (2, 3, 1, ["IL"], "unclear")])
def test_cutoff(lo, hi, v, flag, expected):
    assert decide([lo, hi], [v, 4], [.5, 6], flag) == expected
    assert decide([-hi, -lo], [-6, -.5], [-4, -v], flag) == (
        "negative" if expected == "positive" else "unclear")
    assert joint(["positive", "negative"]) == "unclear"


def test_shuffle():
    first = dict(shuffle=["a", "b"], epochs=2, windows=[[0, 1, 10]])
    second = dict(shuffle=["a"], epochs=1, windows=[[0, 11, 13]])
    compatible([first, second])
    with pytest.raises(ValueError):
        compatible([first, {**second, "shuffle": ["b"]}])
    with pytest.raises(ValueError):
        compatible([first, {**second, "windows": [[0, 8, 11]]}])


def test_decomposition():
    state = {f"heads.{i}.weight": torch.tensor([[i+1.], [-1.-i]]) for i in range(5)}
    assert diagnostic(state, "IX")["depth_variation"] == pytest.approx(0)
    assert diagnostic(state, "IL")["depth_variation"] == pytest.approx(0)
    np.testing.assert_allclose(diagnostic(state, "IM")["norm"], np.sqrt(2)*np.array([15, 13, 10, 6, 1]))
    np.testing.assert_allclose(diagnostic(state, "GI")["norm"],
                               np.sqrt(2)*np.array([15, 14, 12, 9, 5])/100)
    assert diagnostic(state, "IO") is None
