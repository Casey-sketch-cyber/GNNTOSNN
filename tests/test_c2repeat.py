from collections import Counter
from itertools import chain

import pytest

from c2repeat.design import (BATCHES, base_seed, jobs, run_seed, uid, where)
from c2repeat.prepare import draw, legacy_signatures
from jointcount.audit import recover


def test_repeat_identifiers(tmp_path):
    screen, confirm, blind = [list(jobs(k)) for k in ("screen", "confirm", "predict")]
    assert len(set(map(uid, chain(screen, confirm)))) == len(screen)+len(confirm) == 4096
    assert len({where(tmp_path, k) for k in chain(screen, confirm)}) == 4096
    assert set(blind) == {k for k in screen if k[-1] == "fixed"} | set(confirm)
    assert Counter(k[0] for k in blind) == {i: 16 for i in range(64)}
    for b in BATCHES:
        assert run_seed((b, "gineps", "s7")) == run_seed((b, "wl", "fixed")) == 581000+10*b
        assert run_seed((b, "gin0", "c1")) == base_seed(b)+2
    with pytest.raises(ValueError):
        run_seed((8, "pna", "c2"))
    with pytest.raises(ValueError):
        run_seed((64, "gcn", "s1"))


def test_c2_disjoint_splits():
    prior = legacy_signatures()
    assert len(prior) == 4096
    for b in (0, 8, 63):
        sizes = dict(train=8, valid=4, same=12)
        data, keys, info = draw(b, sizes, testing=True)
        assert (data, keys, info) == draw(b, sizes, testing=True)
        assert len(keys) == 48 and not prior.intersection(keys)
        prior.update(keys)
        for split, n in sizes.items():
            if split == "same":
                xs = [data["graphs"][i] for i in data["key"]]
                ys = [1, 0]*n
            else:
                xs, ys = data[split]
            assert len(xs) == len(ys) == 2*n == 2*sum(ys)
            for g, y in zip(xs, ys, strict=True):
                rows, count, _ = recover("C2", split, g)
                assert int(2*count >= len(rows)) == y
            assert info[split]["max_abs_marginal_error"] < 1e-9
