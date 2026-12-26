"""04f 首测保留、固定次数、数值区间方向和错误边界。"""
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def lib(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import gin_mech_repeat as r
    import gin_mech_stats as s
    return r, s


def test_inherited_and_triggers(lib):
    r, _ = lib
    rec = dict(card=0, last_sha256="l", weights_sha256="w", key="new")
    event = dict(**rec, mode="original", state_unchanged=True, commit="c", probe="old", passes=[])
    row = dict(val_score=60.)
    for i in range(10):
        n = 3000+i%2
        event["passes"].append(dict(index=i+1, correct=n, bits=r.packed_bits(np.arange(5000)<n),
                                    inputs="1"*64, logits=str(i)*64, max_change=.01))
    for q in (2999, 3001):
        rec["val"] = dict(correct=q)
        r.check_replay(rec, row, event, "old", "c")
        for bad in ("extra", "nomatch", "inconsistent", "too_far", "card", "state", "probe"):
            ev = deepcopy(event)
            if bad == "extra":
                ev["passes"].append(ev["passes"][0])
            if bad == "nomatch":
                for t in ev["passes"]:
                    t.update(correct=3001, bits=event["passes"][1]["bits"])
            if bad == "inconsistent":
                ev["passes"][0]["inputs"] = "2"*64
            if bad == "too_far":
                ev["passes"][0].update(correct=2998, bits=r.packed_bits(np.arange(5000)<2998))
            if bad == "card":
                ev["card"] = 1
            if bad == "state":
                ev["state_unchanged"] = False
            if bad == "probe":
                ev["probe"] = "different"
            with pytest.raises(ValueError):
                r.check_replay(rec, row, ev, "old", "c")
    rec["val"]["correct"] = 3000
    r.check_replay(rec, row, None, "old", "c")
    with pytest.raises(ValueError):
        r.check_replay(rec, row, event, "old", "c")
    for q in (2998, 3002):
        rec["val"]["correct"] = q
        with pytest.raises(ValueError):
            r.replay_required(rec, row)
    assert len(r.ORIGINALS) == 11 and r.FIRST in r.ORIGINALS


def test_first_bits_and_two_protections(lib):
    _, s = lib
    # 人工使首测与原整数相差一张。原点值必须来自训练记录，位图始终取首次。
    hits = {k: np.zeros((6, 5000), dtype=np.uint8) for k in ("a", "acap")}
    hits["a"][:, :3000] = 1
    hits["acap"][:, :3097] = 1
    counts = {k: v.sum(axis=1).astype(np.int64) for k, v in hits.items()}
    bands = {k: (v.copy(), v.copy()) for k, v in hits.items()}
    hits["a"][0, 3000] = 1
    bands["a"][1][0, 3000] = 1
    tr = {k: [31000]*6 for k in hits}
    item = s.evaluate(4, hits, tr, draws=500, official=counts, envelope=bands)
    assert item["delta"] == 1.94
    assert item["first_probe_delta"] == pytest.approx(1.94-1/300)
    assert item["initial_verdict"] == "recovery" and item["verdict"] == "unclear"
    assert item["sensitivity"]["uniform"]["range"] == pytest.approx([1.9, 1.98])
    assert item["sensitivity"]["envelope"]["range"] == pytest.approx([1.94-1/300, 1.94])
    best = bands["acap"][1].astype(np.int16)-bands["a"][0].astype(np.int16)
    assert item["sensitivity"]["envelope"]["crossed"][1] == s.paired_cross(best, 40404, 500)["adjusted"][1]
    assert item["sensitivity"]["uniform"]["welch"][0] < 1.9
    with pytest.raises(ValueError):
        s.evaluate(4, hits, tr, draws=10, official=counts)


def test_adverse_end_of_interaction(lib):
    _, s = lib
    h = {k: np.zeros((6, 5000), dtype=np.uint8) for k in ("a", "s", "ad10", "sd10")}
    for value in h.values():
        value[:, :3000] = 1
    h["ad10"][:, 2952:3000] = 0
    tr = {k: [35000]*6 for k in h}
    tr["ad10"] = [32750]*6
    x = s.evaluate(1, h, tr, draws=256)
    assert not x["flagged"] and x["initial_verdict"] == "below"
    assert x["sensitivity"]["uniform"]["flagged"] == ["ad10"]
    assert x["sensitivity"]["uniform"]["range"] == pytest.approx([-1.04, -.88])
    assert x["verdict"] == "unclear"
