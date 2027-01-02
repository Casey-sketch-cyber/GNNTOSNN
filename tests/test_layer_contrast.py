"""独立于任何实际模型结果的符号和配对测试。"""
import numpy as np
import pytest

from check_layer_contrast import contrasts


def fixture_hits():
    counts = {"GI": 3800, "GZ": 3850, "GR": 3650,
              "IT": 2550, "ZT": 2650, "RT": 2700}
    return {k: np.tile((np.arange(5000) < n).astype(np.uint8), (8, 1))
            for k, n in counts.items()}


def test_decomposition():
    terms = contrasts(fixture_hits(), 128)["paths"]
    assert terms["IF-ReLU"]["gin"] == 3
    assert terms["IF-ReLU"]["gcn"] == -3
    assert terms["IF-ReLU"]["per_seed"] == [6.]*8
    assert terms["grid-ReLU"]["difference"] == 5
    assert terms["IF-grid"]["difference"] == 1


def test_shared_errors_cancel():
    hits = fixture_hits()
    for i, r in zip(("GI", "GR", "GZ"), ("IT", "RT", "ZT"), strict=True):
        hits[i] = hits[r].copy()
    for term in contrasts(hits, 128)["paths"].values():
        assert term["difference"] == 0 and term["nominal95"] == [0., 0.]


def test_reject_corrupt_bitmap():
    hits = fixture_hits()
    hits["GI"][0, 0] = 2
    with pytest.raises(ValueError):
        contrasts(hits, 64)
