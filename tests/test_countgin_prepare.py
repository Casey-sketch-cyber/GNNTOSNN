"""只生成合成无向图。无需也不打开任何真实压缩包。"""
import stat
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from countgin.base import DATA, FOLDS, read_pack
from countgin.graphs import degrees, geometry, library, parse, simple, subset
from countgin.prepare import partition, split


@pytest.fixture(scope="module")
def dll(tmp_path_factory):
    return library(tmp_path_factory.mktemp("native"))


def make(dll, cases):
    ptr = [0]
    tags, edges = [], []
    for labels, pairs in cases:
        tags.extend(labels)
        edges.extend((ptr[-1]+min(a, b), ptr[-1]+max(a, b)) for a, b in pairs)
        ptr.append(len(tags))
    return geometry(dll, "rb", np.array(ptr, np.int32), np.array(tags, np.int32),
                    np.array(sorted(edges), np.int32).reshape(-1, 2).T)


def test_input_zip(tmp_path, monkeypatch):
    name = "NCI1"
    monkeypatch.setitem(DATA, "n1", (name, 2, 2, 30, "synthetic"))
    path = tmp_path/"synthetic.zip"
    with ZipFile(path, "w") as z:
        for field, text in (("graph_labels", "1\n-1"), ("graph_indicator", "1\n1\n2"),
                            ("node_labels", "1\n0\n1"), ("A", "1, 2\n2, 1\n2, 2")):
            z.writestr(f"{name}/{name}_{field}.txt", text+"\n")
    ptr, tags, edges, y, info = parse(path, "n1")
    assert (ptr.tolist(), tags.tolist(), edges.tolist(), y.tolist()) == (
        [0, 2, 3], [1, 0, 1], [[0], [1]], [1, 0])
    assert info == {"directed_rows": 3, "loop_rows": 1, "duplicate_undirected": 0}


@pytest.mark.parametrize("pairs", [[[0, 1]], [[0, 2], [2, 0]], [[0, 3]], [[-1, 0]]])
def test_bad_edges(pairs):
    with pytest.raises(ValueError):
        simple(np.array([0, 0, 1]), np.array(pairs))


def test_duplicates():
    e, info = simple(np.array([0, 0, 1]), np.array([[0, 1], [1, 0]]*2+[[0, 0]]))
    assert e.tolist() == [[0], [1]]
    assert info == {"directed_rows": 5, "loop_rows": 1, "duplicate_undirected": 1}


def test_color_relabeling_and_nonisomorphic_pair(dll):
    path = [(0, 1), (1, 2)]
    c6 = [(i, (i+1) % 6) for i in range(6)]
    triangles = path+[(2, 0), (3, 4), (4, 5), (5, 3)]
    pack, g, info = make(dll, [([0, 1, 1, 0], path), ([1, 1, 0, 0], [(2, 0), (0, 1)]),
                               ([0, 1, 1, 0], [(1, 0), (0, 2)]),
                               ([0]*6, c6), ([0]*6, triangles)])
    assert g.tolist() == [0, 0, 1, 2, 2]
    assert info["isolates"] == 3 and info["graphs_with_isolates"] == 3
    # 直接用多重集重算每轮颜色的等价关系，逐节点比较，颜色编号本身可以不同。
    adj = [[] for _ in range(24)]
    for x, y in pack["edge"].T:
        adj[x].append(y)
        adj[y].append(x)
    old = pack["colors"][0]
    for new in pack["colors"][1:]:
        keys = [(old[i], tuple(sorted(old[j] for j in nb))) for i, nb in enumerate(adj)]
        for i in range(24):
            assert np.array_equal(new == new[i], [v == keys[i] for v in keys])
        old = new


def test_immutable_star_and_empty(dll):
    a, _, info = make(dll, [([0]*25, [(0, j) for j in range(1, 25)]), ([0, 1], [])])
    assert np.array_equal(a["edge"], a["swap"])
    assert info["switch"]["accepted"] == 0 and info["switch"]["unchanged"] == 2
    assert not info["switch"]["sufficient"] and info["isolates"] == 2
    b, _, audit = make(dll, [([0, 0], [])])
    assert b["edge"].shape == (2, 0) and audit["components"] == 2


def test_acceptance_and_subset(dll):
    rng = np.random.default_rng(6732)
    cases = [(rng.integers(0, 4, 16), [(i, j) for i in range(16) for j in range(i+1, 16)
                                       if rng.random() < .17]) for _ in range(21)]
    a, _, info = make(dll, cases)
    b, _, _ = make(dll, cases)
    assert info["switch"]["sufficient"] and np.array_equal(a["swap"], b["swap"])
    chosen = np.arange(len(cases)) % 2 == 0
    c = subset(a, chosen)
    for graph in (a, c):
        n = int(graph["ptr"][-1])
        assert np.array_equal(degrees(graph["edge"], n), degrees(graph["swap"], n))
    assert np.array_equal(c["colors"][0], np.concatenate([t for t, _ in cases[::2]]))
    expected = sum(len(pairs) for _, pairs in cases[::2])
    assert c["edge"].shape == c["swap"].shape == (2, expected)


def test_groups_and_seal(dll, tmp_path):
    y = np.arange(120, dtype=np.int32) % 2
    g = np.r_[0, 0, np.arange(1, 119)].astype(np.int32)
    f, rec = split(y, g)
    assert np.array_equal(f, split(y, g)[0])
    assert f[0] == f[1] and rec["conflict_groups"] == 1
    assert rec["signature_correct_limit"] == 119 and sum(rec["fold_groups"]) == 119
    a, _, _ = make(dll, [([0, 1, 2], [(0, 2)])]*len(y))
    hashes = partition(tmp_path, a, g, y, f)
    assert len(hashes) == 40
    for i in FOLDS:
        for letter in "THVY":
            p = tmp_path/f"{letter}{i}.npz"
            sealed = letter in "HY"
            assert stat.S_IMODE(p.stat().st_mode) == (0 if sealed else 0o400)
            if sealed:
                p.chmod(0o400)  # 仅本例的临时合成包
            b = read_pack(p, hashes[p.name])
            if letter == "H":
                assert "y" not in b and "g" not in b
                assert len(b["ptr"]) == (f == i).sum()+1
            if letter == "Y":
                assert set(b) == {"g", "y"} and np.array_equal(b["y"], y[f == i])
            if letter in "TV":
                mask = f == (i+1) % 10
                assert np.array_equal(b["y"], y[mask if letter == "V" else ~(mask | (f == i))])
    with pytest.raises(FileExistsError):
        partition(tmp_path, a, g, y, f)
