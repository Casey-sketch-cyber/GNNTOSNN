"""05a 在服务器执行的小规模检验。与真实文章及回复无关。"""
from collections import Counter

import numpy as np
import pytest
import torch

from forum_features import tensors, scaler
import forum_fit as fit
from forum_metrics import (ORDER, PRIMARY, FIXED, GRAPH, RIVALS, aggregate, auc, clusters, score_all,
                           threshold, weighted, weeks_draws, scaled_delta, average_precision)
from forum_nets import NEURAL, Classifier, adjacency
from forum_specs import (GRID, Trial, choose, trials, check_tensor)


def make(n, seed=235):
    rng = np.random.default_rng(seed)
    parent = rng.integers(0, np.maximum(1, np.arange(17)), size=(n, 17), dtype=np.int16)
    dt = rng.integers(1, 60, size=(n, 17))
    pub = rng.integers(1500000000, 1510000000, n)
    node = tensors(pub, pub[:, None]+np.cumsum(dt, axis=1), parent)
    node["y"] = (dt[:, 3]+dt[:, 4]+dt[:, 0] > 101).astype(np.uint8)
    return node


def direct(y, p, t):
    tp = sum((y == 1) & (p >= t))
    tn = sum((y == 0) & (p < t))
    a = (tp+tn)/len(y)
    b = (tp/sum(y == 1)+tn/sum(y == 0))/2
    q = p[y == 1, None]-p[None, y == 0]
    return a, b, (np.sum(q > 0)+.5*np.sum(q == 0))/q.size


def test_cut_and_discrete_scores():
    rng = np.random.default_rng(5)
    for i in range(24):
        y = rng.integers(2, size=21)
        p = rng.integers(0, 8, size=len(y))/8
        v = np.unique(p)
        candidates = [0., *((v[1:]+v[:-1])/2), np.nextafter(1., 2.)]
        for j, metric in enumerate(PRIMARY):
            best = min(candidates, key=lambda x: (-round(direct(y, p, x)[j], 11), abs(x-.5), x))
            assert threshold(y, p, metric) == best
        assert auc(y, p) == direct(y, p, .5)[2]
        assert abs(average_precision(y, p) -
                   np.mean([y[p >= z].mean() for z in p[y == 1]])) < 1.e-14
    assert threshold(np.array([0, 1, 0]), np.ones(3), "balanced", True) > 1
    with pytest.raises(ValueError):
        auc(np.ones(5), np.arange(5)/5)


def test_bootstrap_matches_expanded_data():
    y = np.array([1, 0, 0, 1, 0, 1, 1, 0, 0, 0])
    w = np.array([0, 1, 1, 4, 7, 9, 9, 10, 10, 10])
    p = np.array([.8, .8, .1, .1, .5, .2, .9, .3, .3, .3])
    for width in (1, 4):
        ids, ix = clusters(w, width)
        row = aggregate(y, p, .25, ix)
        counts = weeks_draws(np.random.default_rng(31), 112, np.array(row["pos"]), np.array(row["neg"]))
        pp, nn = counts@row["pos"], counts@row["neg"]
        assert (pp > 0).all() and (nn > 0).all()
        for j, metric in enumerate(PRIMARY):
            vals = weighted(row, counts, pp, nn, metric)
            for r, a in enumerate(counts):
                k = np.repeat(np.arange(len(y)), a[ix].astype(int))
                brute = direct(y[k], p[k], .25)
                np.testing.assert_allclose(vals[r], [brute[j], brute[2]], atol=1.e-14, rtol=0)
        other = aggregate(y, 1.-p, .25, ix)
        d = scaled_delta([row, other]*4, [row], "auc")
        assert d == pytest.approx(50*(other["metrics"]["auc"]-row["metrics"]["auc"]))


def test_bootstrap_multilevel_and_direction():
    w = np.repeat(np.arange(8), 8)
    y = np.arange(len(w))%2
    assert len(RIVALS) == 11 and len(GRAPH) == 4 and "ginmean" not in RIVALS
    prob = {m: [(y.astype(float) if m in ("gin", "ginmean") else 1.-y, .5)]*
            (1 if m in FIXED else 8) for m in ORDER}
    report, _ = score_all(y, w, prob, "accuracy", 70)
    assert report["main"]["all_rivals"] and report["main"]["graph"]
    assert not report["main"]["contrasts"]["ginmean"]["auc"]["passed"]
    prob["gru"] = prob["gin"]
    report, _ = score_all(y, w, prob, "balanced", 70)
    assert not report["main"]["all_rivals"] and report["main"]["graph"]
    prob["pna"] = prob["gin"]
    report, _ = score_all(y, w, prob, "accuracy", 70)
    assert not report["main"]["graph"]
    prob["gin"] = prob["sage"]
    report, _ = score_all(y, w, prob, "accuracy", 70)
    assert report["main"]["contrasts"]["pna"]["auc"]["reverse"]


def test_panel_ties_and_budget():
    early = trials()
    assert len(early) == 9*8*2+80*2+9 == 313
    assert len({t.key for t in early}) == 313
    plan = choose({t.key: {"val_auc": .5} for t in early})
    later = trials(plan)
    assert all(t.candidate == 0 for t in later)
    assert len(later) == 90 and len([t for t in later if t.seed]) == 88
    assert len({t.lane for t in early}) == 17
    for name, count in Counter(t.lane for t in early).items():
        assert count == (18 if name.startswith("net") else 20 if name.startswith("tree") else 9)
    for t in later:
        if t.model in NEURAL:
            assert t.lane.startswith(f"net{(t.seed-5111)%2}")
    assert all(t in early for t in later if t.model in FIXED)
    assert len(GRID["time"]) == len(GRID["full"]) == 40


def test_adjacency_gin_and_mean():
    p = torch.zeros((1, 17), dtype=torch.int64)
    x = torch.ones((1, 17, 1))
    a, b = [adjacency(p, k) for k in ("gin", "ginmean")]
    assert torch.equal(a, a.transpose(-1, -2)) and a.sum() == 32
    assert (a@x)[0, 0, 0] == 16 and torch.equal(b@x, x)
    assert torch.allclose(adjacency(p, "gcn")[0, 0, 1], torch.tensor(1./np.sqrt(34.), dtype=torch.float32))
    assert adjacency(p, "gatv2").sum() == 49
    assert adjacency(p, "sets") is None
    fit.reproducible(911)
    g = Classifier("gin", .2, 1.)
    fit.reproducible(911)
    h = Classifier("ginmean", .2, 1.)
    assert fit.initial(g) == fit.initial(h)
    assert len(g.layers) == 3 and all(q.eps.requires_grad for q in g.layers)


def test_pack_labels():
    t = make(512)
    check_tensor(t, 512, True)
    with pytest.raises(ValueError):
        check_tensor(t, 512, False)
    t["parent"][:, -1] = 16
    with pytest.raises(ValueError):
        check_tensor(t, 512, True)


@pytest.mark.parametrize("name", ORDER)
def test_fit_reload_cpu(tmp_path, monkeypatch, name):
    monkeypatch.setattr(fit, "EPOCHS", 2)
    monkeypatch.setattr(fit, "BOOST", 4)
    tr, v = make(620), make(121, 94)
    norm = scaler(tr)
    task = Trial(name, min(1, len(GRID[name])-1), 0 if name in FIXED else 5101)
    dest = tmp_path/task.key
    record = fit.one_fit(task, tr, v, norm, "balanced", dest, "cpu")
    assert record["reload_exact"] and record["chosen"] > 0
    assert len(record["epochs"]) >= 1
    q = fit.predict(task, norm, dest/task.filename, v, "cpu")
    assert auc(v["y"], q) == record["val_auc"]
    if name in NEURAL:
        assert record["parameters"] > 0 and len(record["epochs"]) == 2
        assert record["epochs"][0]["max_grad"] > 0
    if name == "time":
        from forum_features import TIME_WIDTH
        v["full"][:, TIME_WIDTH:] += 1000.
        v["node"] += 10.
        assert np.array_equal(q, fit.predict(task, norm, dest/task.filename, v, "cpu"))
    with pytest.raises(FileExistsError):
        fit.one_fit(task, tr, v, norm, "accuracy", dest, "cpu")


@pytest.mark.parametrize("c", [.0001, 1., 1000.])
def test_logistic_coefficients_are_in_original_coordinates(c):
    from scipy.special import expit
    data = make(1701)
    stats = scaler(data)
    w, meta = fit.logistic(data, stats, c)
    x = (data["full"].astype(float)-stats["full_mu"])/stats["full_sd"]
    y = data["y"].astype(float)
    z = x@w[:-1]+w[-1]
    p = expit(z)
    np.testing.assert_allclose(p, fit.fixed_prob("logit", w, data, stats), atol=1.e-13, rtol=0)
    loss = np.logaddexp(0., (1.-2*y)*z).mean()+np.sum(w[:-1]**2)/(2*c*len(y))
    grad = np.r_[((p-y)@x+w[:-1]/c), np.sum(p-y)]/len(y)
    assert meta["status"] == 0
    assert abs(meta["objective"]-loss) < 1.e-12 and abs(grad).max() < 1.e-5
    assert meta["gradient"] == pytest.approx(abs(grad).max(), abs=1.e-11)
