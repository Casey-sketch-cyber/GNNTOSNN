import hashlib
import json
import os
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
import torch
from conftest import ROOT
from torch_geometric.data import Data

from gnn2snn.graphs import archives
from gnn2snn.graphs.archives import ARCHIVES, prepare_raw
from gnn2snn.graphs.datasets import Inputs, mnist75_indices
from gnn2snn.graphs.stats import count_one_way, measure

# 任务 02 §2。MNIST-75 记录划分后的图数，另查原始训练集大小。
TARGETS = {
    "mnist-sp": ((55000, 5000, 10000), 70.6, 564.5, 8.0, 2.05),
    "cifar10-sp": ((45000, 5000, 10000), 117.6, 941, 8.0, 1.92),
    "mnist-75": ((55000, 5000, 10000), 75, 1393, 18.6, 6.8),
    "pascalvoc-sp": ((8498, 1428, 1429), 479.4, 2710, 5.65, None),
}


def verify_stats(name, row):
    counts, nodes, edges, avg, std = TARGETS[name]
    assert tuple(row["graphs"][s] for s in ("train", "val", "test")) == counts
    assert row["nodes_per_graph"]["mean"] == pytest.approx(nodes, rel=0.02)
    assert row["edges_per_graph"]["mean"] == pytest.approx(edges, rel=0.02)
    assert row["in_degree"]["mean"] == pytest.approx(avg, rel=0.02)
    assert row["in_degree"]["std"] > 0
    if std is not None:
        assert row["in_degree"]["std"] == pytest.approx(std, rel=0.02)
    if name in ("mnist-sp", "cifar10-sp"):
        assert row["out_degree"]["min"] == row["out_degree"]["max"] == 8
        assert row["zero_in_degree_nodes"] > 0
        assert row["nodes_with_self_loop"] == 0
        assert 0.18 < row["one_way_fraction"] < 0.23
    if name == "mnist-75":
        assert row["original_graphs"] == {"train": 60000, "test": 10000}
        assert row["symmetric"]
        assert 0.04 < row["self_loop_fraction"] < 0.06
        lo, hi = row["raw_pos_range"]
        assert 0 <= lo < hi <= 28 and hi > 20
        assert row["pos_divisor"] == 28


@pytest.mark.parametrize("name", TARGETS)
def test_report(name):
    report = json.loads((ROOT / "results/stage0/data_stats.json").read_text(encoding="utf-8"))
    assert set(report["datasets"]) == set(TARGETS)
    row = report["datasets"][name]
    assert row["sha256"] == ARCHIVES[name][1]
    verify_stats(name, row)


@pytest.mark.parametrize("name", TARGETS)
def test_u1_recount(name):
    path = os.environ.get("GNN2SNN_DATA")
    if not path:
        pytest.skip("设置 GNN2SNN_DATA 以重算全部图的统计")
    row = measure(Path(path), name)
    verify_stats(name, row)
    stored = json.loads((ROOT / "results/stage0/data_stats.json").read_text(encoding="utf-8"))
    assert row == {k: v for k, v in stored["datasets"][name].items() if k not in ("url", "sha256")}


def test_mnist75_split():
    train, val = mnist75_indices()
    assert (len(train), len(val)) == (55_000, 5_000)
    np.testing.assert_array_equal(np.sort(np.r_[train, val]), np.arange(60_000))
    assert hashlib.sha256(val.tobytes()).hexdigest() == (
        "daa1edbb015d056afe63bf18ed456ab49e07d78f3ecf993b5a9f55067c858d4b"
    )


def test_position_order_scaling_loops_and_no_edge_features():
    graph = Data(
        x=torch.tensor([[0.5]]),
        pos=torch.tensor([[14, 21]]),
        y=torch.tensor(2),
        edge_index=torch.tensor([[0], [0]]),
        edge_attr=torch.ones(1),
    )
    scaled = Inputs("mnist-75")(graph)
    torch.testing.assert_close(scaled.x, torch.tensor([[0.5, 0.5, 0.75]]))
    assert torch.equal(scaled.edge_index, graph.edge_index)
    assert scaled.edge_attr is None
    torch.testing.assert_close(Inputs("mnist-sp")(graph).x, torch.tensor([[0.5, 14, 21]]))


def test_pascal_standardization():
    graph = Data(x=torch.zeros(1, 14), y=torch.tensor([20]), edge_index=torch.tensor([[0], [0]]))
    processed = Inputs("pascalvoc-sp")(graph)
    assert processed.x.shape == (1, 14)
    assert processed.x[0, 0].item() == pytest.approx(-0.45824501 / 0.25952947)
    assert processed.x[0, -1].item() == pytest.approx(-234.72206 / 140.07195)


def test_directed_edges():
    count = count_one_way(np.array([0, 1, 0, 2]), np.array([1, 0, 2, 2]), 3)
    assert count == 1
    assert json.dumps({"one_way_edges": count}) == '{"one_way_edges": 1}'


def test_reject_corrupt_archive(tmp_path):
    (tmp_path / "MNIST_v2.zip").write_bytes(b"bad")
    with pytest.raises(ValueError, match="SHA-256"):
        prepare_raw(tmp_path / "ds", tmp_path, "mnist-sp")
    assert not (tmp_path / "ds").exists()


@pytest.mark.parametrize("failure", ["timeout", "wrong_content"])
def test_voc_download_uses_verified_mirror_once(tmp_path, monkeypatch, failure):
    name = "pascalvoc-sp"
    primary = ARCHIVES[name][0]
    content = BytesIO()
    with ZipFile(content, "w") as z:
        for split in ("train", "val", "test"):
            z.writestr(f"voc_superpixels_edge_wt_region_boundary/{split}.pickle", split)
    payload = content.getvalue()
    monkeypatch.setitem(ARCHIVES, name, (primary, hashlib.sha256(payload).hexdigest()))
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        if url == primary:
            if failure == "timeout":
                raise TimeoutError
            return BytesIO(b"<html>temporarily unavailable</html>")
        return BytesIO(payload)

    monkeypatch.setattr(archives, "urlopen", fetch)
    cache, root = tmp_path / "cache", tmp_path / "graphs"
    for _ in range(2):
        prepare_raw(root, cache, name, download=True)
    assert calls == [primary, archives.VOC_MIRROR]
    assert (cache / "pascalvocsp.zip").read_bytes() == payload
    assert (root / name / "raw/train.pickle").read_bytes() == b"train"


def test_failed_download_leaves_no_data_or_partial_cache(tmp_path, monkeypatch):
    monkeypatch.setattr(archives, "urlopen", lambda url, timeout: BytesIO(b"bad"))
    cache, root = tmp_path / "cache", tmp_path / "graphs"
    with pytest.raises(RuntimeError, match="未能下载并校验通过") as exc:
        prepare_raw(root, cache, "pascalvoc-sp", download=True)
    assert all(url in str(exc.value) for url in (ARCHIVES["pascalvoc-sp"][0], archives.VOC_MIRROR))
    assert not list(cache.iterdir())
    assert not root.exists()
