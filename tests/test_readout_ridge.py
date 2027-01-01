import sys

import numpy as np
import pytest
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))

from readout_ridge import GRID, centered, choose, design, fit, fingerprint, logits


def reference(x, y, hold, p):
    mu = x.mean(axis=0)
    sd = x.std(axis=0)
    keep = sd > 1.e-12
    z = (x[:, keep]-mu[keep])/sd[keep]
    ys = np.eye(10)[y]
    # 增广最小二乘，与正式 Cholesky 实现无共同求解代码。
    a = np.vstack([z, np.eye(z.shape[1])*np.sqrt(p*len(z))])
    b = np.vstack([ys-ys.mean(axis=0), np.zeros((z.shape[1], 10))])
    w = np.linalg.lstsq(a, b, rcond=None)[0]
    return (hold[:, keep]-mu[keep])/sd[keep]@w+ys.mean(axis=0)


def test_known_solution():
    x = np.random.default_rng(71).standard_normal((120, 20))
    x[:, 0] = 100
    x[:, 1] = x[:, 3]
    x[90:, 0] += 500
    x[:, 4] = 0.
    y = np.arange(120) % 10
    a, b = np.arange(90), np.arange(90, 120)
    model, rec = fit(x, y, a, b)
    counts = [int((reference(x[a], y[a], x[b], p).argmax(axis=1) == y[b]).sum()) for p in GRID]
    assert counts == rec["correct"] and rec["selected"] == choose(counts)
    assert choose([2]*6) == 10. and rec["used"] == 19 and model["scale"][4] == 0.
    np.testing.assert_allclose(logits(model, x), reference(x, y, x, rec["selected"]), atol=1.e-11)
    assert fingerprint(model) == rec["fingerprint"]
    with pytest.raises(ValueError):
        fit(x, y, a, b-1)


def test_compare_inputs():
    rng = np.random.default_rng(82)
    features = dict(means=rng.standard_normal((10, 5, 146)),
                    edge=rng.standard_normal((10, 4, 11, 146)))
    b, t, p = [design(features, k) for k in ("B", "T", "P")]
    assert t.shape == p.shape == (10, 4234) and b.shape == (10, 3796)
    np.testing.assert_array_equal(b, t[:, :3796])
    np.testing.assert_array_equal(b, p[:, :3796])
    assert not np.array_equal(t, p)
    features["edge"][:, 0] = 1.e8
    features["edge"][:, :, 8:10] = -1.e8
    for k, old in zip(("B", "T", "P"), (b, t, p), strict=True):
        np.testing.assert_array_equal(old, design(features, k))
    x = design(features, "sum")
    w = rng.normal(size=(146, 10))
    y = np.arange(10)
    m0 = design(features, "m0")
    m = m0.mean(axis=0)
    hits, info = centered(x@w, m0, m, w, y)
    np.testing.assert_array_equal(hits, ((design(features, "branches")+m)@w).argmax(axis=1) == y)
    assert info["after"]-info["before"] == info["gain"]-info["loss"]
