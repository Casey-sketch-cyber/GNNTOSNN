"""不读取测试集，用可手算的矩阵检查重采样、区间与成本。"""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture()
def stats(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import gin_estimates
    return gin_estimates


def test_cross_against_scalar(stats):
    rng = np.random.Generator(np.random.PCG64(912))
    snn = np.array([[1, 1, 1, 0], [0, 0, 1, 1]], dtype=bool)
    ann = np.array([[1, 1, 1, 0], [1, 0, 1, 0]], dtype=bool)
    actual = stats.cross(snn, ann, 912, draws=100)
    samples = rng.integers(0, 2, size=(100, 2, 2))
    images = rng.integers(0, 4, size=(100, 4), dtype=np.int32)
    delta = [100 * (snn[s[0]][:, idx].mean() - ann[s[1]][:, idx].mean())
             for s, idx in zip(samples, images, strict=True)]
    for level in stats.LEVELS:
        np.testing.assert_allclose(actual[str(level)],
                                   np.quantile(delta, [(1-level)/2, (1+level)/2]))
    repeated = np.repeat(snn[:1], 5, axis=0)
    assert stats.cross(repeated, repeated, 100, draws=201)["0.975"] == [0., 0.]


def test_verdict_and_intervals(stats):
    from scipy.stats import ttest_ind
    a = np.array([55., 54., 51., 55., 57.])
    b = np.array([55., 56., 57., 58., 59.])
    limits = ttest_ind(a, b, equal_var=False).confidence_interval(.975)
    np.testing.assert_allclose(stats.welch(a, b)["0.975"], limits)
    assert stats.verdict(1., [[.1, 2.], [.01, 1.99]]) == "snn"
    assert stats.verdict(-1., [[-2., -.01], [-2., -.02]]) == "ann"
    assert stats.verdict(1., [[0., 2.], [.01, 1.99]]) == "unresolved"
    assert stats.verdict(.99, [[.1, 1.], [.01, 1.99]]) == "unresolved"


def test_cost_budget(stats):
    out = stats.common_budget([(200, 90), (7, 40)], [(5, 50), (5, 42)])
    assert out["seconds"] == 10
    assert out["ann"]["mean"] == 50 and out["ann"]["mean_trials"] == 2
    assert 4700 < out["snn"]["empty"] < 5300 and out["snn"]["mean"] == 40
