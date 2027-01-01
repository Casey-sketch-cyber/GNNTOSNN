"""三种旧基线加使用全部颜色对的联合直方图核。"""
from itertools import product
import pickle
import signal
import time

import numpy as np
from sklearn.svm import SVC

from synrace.classic import classify, fit_svm, fit_tree
from synrace.common import CS, check, read, write
from synrace.features import wl_gram
from .features import DIM, joint, simple


def prorate(fx, h):
    x = fx[:, :h*DIM]
    norms = np.asarray(x.multiply(x).sum(axis=1)).ravel()
    check((norms > 0).all(), "empty histogram")
    return x, norms


def pair_kernel(model, x):
    cfg = model["config"]
    raw, norm = prorate(x, cfg["h"])
    return wl_gram(raw, model["train"], norm, model["norm"], cfg["cosine"])


def select_joint(x, vx, labels, truth, seed):
    rows, chosen, state, answers = [], None, None, None
    for h, cosine in product((1, 2, 3), (False, True)):
        train, norms = prorate(x, h)
        shared = dict(train=train, norm=norms, config=dict(h=h, cosine=cosine))
        k, vk = pair_kernel(shared, x), pair_kernel(shared, vx)
        check(np.isfinite(k).all() and np.isfinite(vk).all(), "joint kernel")
        for c in CS:
            start = time.monotonic()
            svc = SVC(kernel="precomputed", C=c, tol=.001, cache_size=256,
                      max_iter=-1, random_state=seed)
            signal.alarm(600)
            try:
                svc.fit(k, labels)
                check(svc.fit_status_ == 0, "convergence")
                pred = svc.predict(vk)
            finally:
                signal.alarm(0)
            row = dict(**shared["config"], C=c, valid=int(np.sum(pred == truth)),
                       iters=int(svc.n_iter_[0]), seconds=round(time.monotonic()-start, 5))
            rows.append(row)
            if chosen is None or row["valid"] > rows[chosen]["valid"]:
                chosen = len(rows)-1
                state = dict(**shared, model=svc)
                answers = pred.copy()
                train_count = int((svc.predict(k) == labels).sum())
    check(len(rows) == 42, "joint grid size")
    end = chosen % len(CS)
    boundary = end in (0, len(CS)-1)
    limited = boundary and rows[chosen+(1 if end == 0 else -1)]["valid"] < rows[chosen]["valid"]
    return state, dict(grid=rows, chosen=chosen, valid=rows[chosen]["valid"], train=train_count,
                       boundary=boundary, limited=limited), answers


def infer(alg, model, graphs, features=None):
    if alg == "joint":
        x = joint(graphs) if features is None else features
        return model["model"].predict(pair_kernel(model, x))
    if alg in ("tree", "svm") and features is None:
        features = simple(graphs)
    return classify(alg, model, graphs, features)


def fit(alg, tv, seed, dest):
    (tr, y), (va, v) = tv
    y, v = np.array(y), np.array(v)
    if alg == "joint":
        fx, vx = joint(tr), joint(va)
        state, item, expected = select_joint(fx, vx, y, v, seed)
    else:
        fx, vx = (None, None) if alg == "wl" else (simple(tr), simple(va))
        if alg == "tree":
            state, item, expected = fit_tree(fx, vx, y, v, seed)
        else:
            state, item, expected = fit_svm(alg, tr, va, y, v, fx, vx, seed)
    sha = write(dest, pickle.dumps(state, protocol=5))
    saved = pickle.loads(read(dest, sha))
    check(np.array_equal(infer(alg, saved, va, vx), expected), "classic reload")
    if alg in ("svm", "tree"):
        check(2*item["valid"] == len(v) and 2*item["train"] == len(y), "paired control")
    item.update(seed=seed, model_sha=sha, v_size=len(v), t_size=len(y), reload_ok=True)
    return item
