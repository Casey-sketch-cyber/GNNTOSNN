from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp

import pytest

from c2repeat.design import (NEURAL, base_seed, data_paths, jobs, read_bag, record,
                             run_seed, where)
from c2repeat.fit import audit, configure, selected, train
from c2repeat.prepare import draw
from synrace.common import schedule


def test_same_small_budget():
    assert schedule(0) == (32, 24, 48)
    assert len(tuple(jobs("screen"))) == 3328
    assert len(tuple(jobs("confirm"))) == 768
    picks = {"8": {k: 3 for k in NEURAL}}
    assert selected((8, "gcn", "c1"), picks) == 3
    assert selected((8, "sage", "s7"), picks) == 7
    assert selected((8, "wl", "fixed"), picks) is None
    assert run_seed((8, "pna", "c0")) == base_seed(8)+1


def try_other(path):
    return path.read_bytes()


def test_stage_guards(tmp_path):
    bag = 8
    (tmp_path/"bags").mkdir()
    (tmp_path/"blind").mkdir()
    forbidden = tmp_path/"blind"/"unrelated"
    forbidden.write_bytes(b"fixture")
    data, _, _ = draw(bag, dict(train=64, valid=16, same=4), testing=True)
    hashes = {k: record(p, data[k]) for k, p in zip(("train", "valid"), data_paths(tmp_path, bag))}
    meta = {"batches": {"8": {"files": hashes}}}
    tv = read_bag(tmp_path, meta, bag)
    assert list(map(lambda z: len(z[0]), tv)) == [128, 32]
    marker = "different-experiment"
    key = (8, "joint", "fixed")
    with ProcessPoolExecutor(1, mp_context=mp.get_context("fork"), initializer=configure,
                             initargs=(tmp_path, marker, meta)) as pool:
        with pytest.raises(PermissionError):
            pool.submit(try_other, forbidden).result()
        assert pool.submit(train, (key, None)).result()[0] == "8/joint/fixed"
        with pytest.raises(ValueError):
            pool.submit(train, (key, None)).result()
    assert audit(tmp_path, marker, key, None)["reload_ok"]
    assert where(tmp_path, key).is_file()
    with pytest.raises(ValueError):
        audit(tmp_path, "wrong", key, None)
