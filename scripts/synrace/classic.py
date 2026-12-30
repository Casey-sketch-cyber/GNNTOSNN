"""三种非神经参赛者。训练时保存所选全部变换与分类器，推断时不重新拟合。"""
from __future__ import annotations

from itertools import product
import pickle
import signal
import time

import lightgbm as lgb
import numpy as np
from sklearn.svm import SVC

from .common import CS, TRAD, base_seed, check, read, write
from .features import (local_gram, stacked, standard, stats, train_stats, wl_features,
                       wl_gram)


def kernels(kind, train, valid, fx, vx):
    if kind == "wl":
        for degree in (False, True):
            train_wl = wl_features(train, degree, 4)
            valid_wl = wl_features(valid, degree, 4, train_wl[2])
            for h in range(1, 5):
                tr, tn, vocab = stacked(train_wl, h)
                va, vn, _ = stacked(valid_wl, h)
                for cosine in (False, True):
                    spec = dict(degree=degree, h=h, cosine=cosine)
                    state = dict(train=tr, norm=tn, vocab=vocab)
                    yield spec, state, wl_gram(tr, tr, tn, tn, cosine), wl_gram(va, tr, vn, tn, cosine)
    else:
        for h in (1, 3):
            norm = train_stats(fx, h)
            tr, va = standard(fx, norm), standard(vx, norm)
            for gamma in (None, 1/16, 1., 16.):
                spec = dict(h=h, gamma=gamma)
                state = dict(train=tr, norm=norm)
                yield spec, state, local_gram(tr, tr, gamma), local_gram(va, tr, gamma)


def fit_svm(kind, tr, va, y, v, fx, vx, seed):
    runs, best = [], None
    for cfg, fitted, kernel, vk in kernels(kind, tr, va, fx, vx):
        check(np.isfinite(kernel).all() and np.isfinite(vk).all(), "kernel")
        for c in CS:
            start = time.monotonic()
            model = SVC(kernel="precomputed", C=c, tol=.001, cache_size=256,
                        max_iter=-1, random_state=seed)
            # 独立工作进程，使用操作系统的硬时限，超时直接退出并由上级留存现场。
            signal.alarm(600)
            try:
                model.fit(kernel, y)
                check(model.fit_status_ == 0, "failed convergence")
                pred = model.predict(vk)
                valid = int(np.sum(pred == v))
            finally:
                signal.alarm(0)
            row = dict(cfg, C=c, valid=valid, iters=int(model.n_iter_[0]),
                       seconds=round(time.monotonic()-start, 5))
            runs.append(row)
            if best is None or valid > runs[best[0]]["valid"]:
                best = (len(runs)-1, dict(config=dict(cfg, C=c), model=model,
                                          **fitted), pred.copy(),
                        int(np.sum(model.predict(kernel) == y)))
        print("kernel", kind, len(runs), flush=True)
    i, state, expected, train_count = best
    check(len(runs) == (112 if kind == "wl" else 56), "SVM grids")
    end = i % len(CS)
    boundary = end in (0, len(CS)-1)
    limited = boundary and runs[i + (1 if end == 0 else -1)]["valid"] < runs[i]["valid"]
    info = dict(grid=runs, chosen=i, train=train_count, valid=runs[i]["valid"],
                boundary=boundary, limited=bool(limited))
    return state, info, expected


def fit_tree(fx, vx, y, v, seed):
    runs, best = [], None
    for h, leaves, minleaf in product((1, 3), (7, 31), (4, 12)):
        end = (1+2*h)*20*21
        train = lgb.Dataset(fx[:, :end], label=y)
        valid = lgb.Dataset(vx[:, :end], label=v, reference=train)
        tracker = []
        checkpoint = [None]
        def measure(p, dataset):
            check(np.isfinite(p).all(), "tree prediction")
            score = int(np.sum((p > .5) == v))
            loss = -float(np.log(np.maximum(1.e-15, np.where(v == 1, p, 1-p))).mean())
            tracker.append((score, loss))
            now = len(tracker)-1
            if checkpoint[0] is None or (-score, loss) < checkpoint[0][:2]:
                checkpoint[0] = (-score, loss, now, p.copy())
            return [("correct", score, True), ("ce", loss, False)]
        def stop(env):
            if env.iteration - checkpoint[0][2] >= 45:
                raise lgb.callback.EarlyStopException(checkpoint[0][2], env.evaluation_result_list)
        params = dict(objective="binary", metric="None", num_leaves=leaves,
                      min_data_in_leaf=minleaf, learning_rate=.05, lambda_l2=1.,
                      num_threads=1, seed=seed, force_col_wise=True, deterministic=True,
                      verbosity=-1)
        start = time.monotonic()
        tree = lgb.train(params, train, num_boost_round=400, valid_sets=[valid],
                         feval=measure, callbacks=[stop], keep_training_booster=True)
        neg, loss, tick, probs = checkpoint[0]
        best_round = tick+1
        runs.append(dict(h=h, leaves=leaves, minleaf=minleaf, valid=-neg, loss=loss,
                         ticks=len(tracker), best_tick=best_round,
                         seconds=round(time.monotonic()-start, 5), trace=tracker))
        if best is None or (neg, loss) < best[0]:
            text = tree.model_to_string(num_iteration=best_round)
            train_probs = tree.predict(fx[:, :end], num_iteration=best_round, num_threads=1)
            best = ((neg, loss), len(runs)-1, dict(end=end, text=text),
                    (probs > .5).astype(np.int64), int(np.sum((train_probs > .5) == y)))
        print("tree", len(runs), flush=True)
    _, i, state, expected, train_count = best
    info = dict(grid=runs, chosen=i, train=train_count, valid=runs[i]["valid"],
                limited=runs[i]["ticks"] == 400 and runs[i]["best_tick"] >= 381)
    return state, info, expected


def classify(kind, state, graphs, computed=None):
    if kind == "wl":
        c = state["config"]
        wl = wl_features(graphs, c["degree"], c["h"], state["vocab"])
        x, n, _ = stacked(wl, c["h"])
        k = wl_gram(x, state["train"], n, state["norm"], c["cosine"])
    else:
        raw = stats(graphs) if computed is None else computed
        if kind == "tree":
            tree = lgb.Booster(model_str=state["text"])
            p = tree.predict(raw[:, :state["end"]], num_threads=1)
            check(np.isfinite(p).all(), "tree output")
            return (p > .5).astype(np.int64)
        k = local_gram(standard(raw, state["norm"]), state["train"], state["config"]["gamma"])
    check(np.isfinite(k).all(), "blind kernel")
    return state["model"].predict(k)


def fit(task, bag, tv, folder):
    (tr, y), (va, v) = tv
    y, v = np.array(y), np.array(v)
    fx, vx = stats(tr), stats(va)
    seed = base_seed(task, bag)
    all_info = {}
    for kind in TRAD:
        if kind == "tree":
            state, info, expected = fit_tree(fx, vx, y, v, seed)
        else:
            state, info, expected = fit_svm(kind, tr, va, y, v, fx, vx, seed)
        path = folder / (kind+".pkl")
        sha = write(path, pickle.dumps(state, protocol=5))
        reloaded = pickle.loads(read(path, sha))
        check(np.array_equal(classify(kind, reloaded, va, vx), expected), "classic reload")
        info.update(seed=seed, model_sha=sha, v_size=len(v), t_size=len(y), reload_ok=True)
        all_info[kind] = info
    return all_info


def blind(receipt, folder, parts):
    results = {p: {} for p in parts}
    for name, graphs in parts.items():
        features = stats(graphs)
        for kind in TRAD:
            state = pickle.loads(read(folder / (kind+".pkl"), receipt[kind]["model_sha"]))
            results[name][kind] = [classify(kind, state, graphs, features).tolist()]
    return results
