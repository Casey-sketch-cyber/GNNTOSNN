from copy import deepcopy
import random

import pytest

from c2repeat.design import ALL, NEURAL, jobs, uid
from c2repeat.evaluate import constraints, counts, keys
from c2repeat.metrics import analyze, crosscheck


def test_key_matching():
    assert set(jobs("predict")) == {k for b in range(64) for k in keys(b)}
    rng = random.Random(170)
    p = list(range(512))
    rng.shuffle(p)
    y = [0]*512
    for i, j in enumerate(p):
        y[j] = i % 2 == 0
    assert counts(y, p, "gin0") == "2"*256
    assert counts([1-v for v in y], p, "gat") == "0"*256
    assert counts([1]*512, p, "svm") == "1"*256
    with pytest.raises(ValueError):
        counts(y, p, "tree")
    with pytest.raises(ValueError):
        counts(y, [1]*512, "gcn")


def simulate():
    rng = random.Random(1802)
    scores = {}
    for key in jobs("predict"):
        a = key[1]
        n = (248 if a == "gineps" else 120)+rng.randint(-8, 8)
        scores[uid(key)] = "1"*256 if a in ("svm", "tree") else "2"*n+"1"*(256-n)
    return scores, {a: {"limited": False} for a in ALL}


def test_paired_validation():
    scores, flags = simulate()
    out = analyze(scores, flags)
    assert out["passed"] == ["gineps"]
    assert out["first"] == ["gineps"]
    assert crosscheck(scores, flags, out)["verified"]
    bad = deepcopy(out)
    bad["results"]["gcn"]["pairs"][1] = .3125
    with pytest.raises(ValueError):
        crosscheck(scores, flags, bad)
    flags["wl"]["limited"] = True
    out = analyze(scores, flags)
    assert out["passed"] == []
    assert out["claims"]["gineps"]["failed"] == ["unrestricted"]
    assert crosscheck(scores, flags, out)["passed"] == []


def test_ties_and_controls():
    scores, flags = simulate()
    scores = dict.fromkeys(scores, "1"*256)
    out = analyze(scores, flags)
    assert len(out["first"]) == 10 and not out["passed"]
    assert crosscheck(scores, flags, out)["verified"]
    assert out["claims"]["gin0"]["holm"] == 1
    scores["7/tree/fixed"] = "2"+"1"*255
    with pytest.raises(ValueError):
        analyze(scores, flags)


def test_flags_use_batch_units():
    rows = {}
    for i in range(64):
        c = dict(train=66 if i < 32 else 67, best_tick=46, reason="limit" if i < 31 else "patience")
        rows[str(i)] = {a: dict(confirm=[c, c]) if a in NEURAL else dict(limited=i < 32) for a in ALL}
    f = constraints(rows)
    assert f["gin0"] == dict(total=128, low=64, late=62, limited=True)
    assert f["wl"]["limited"]
    rows["0"]["wl"]["limited"] = False
    assert not constraints(rows)["wl"]["limited"]
