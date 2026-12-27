"""三种统计树、局部度统计 SVM、两种 WL 核 SVM。"""
import os
import pickle
import time

import lightgbm as lgb
import numpy as np
from sklearn.svm import SVC

from .base import check, digest, fingerprint, need
from .features import kernels, statistics
from .spec import KERNEL_GRID, RBF_GRID, ROUNDS, TREE_GRID, TREE_WAIT, TREES


def valid_score(pred, y):
    return int((pred == y).sum())


def tree_label(raw):
    need(np.isfinite(raw).all(), "树预测非有限")
    return (raw > .5).astype(np.int32) if raw.ndim == 1 else raw.argmax(1).astype(np.int32)


def curve(p, y):
    p = np.column_stack([1-p, p]) if p.ndim == 1 else p
    p_true = np.clip(p[np.arange(len(y)), y], 1.e-300, 1)
    return valid_score(tree_label(p), y), float(-np.log(p_true).mean())


def tree_fit(k, z, y, v, yv, cfg):
    leaves, minimum = TREE_GRID[cfg]
    params = dict(objective="binary" if k == 2 else "multiclass", metric="None", verbosity=-1,
                  learning_rate=.05, num_leaves=leaves, min_data_in_leaf=minimum,
                  num_threads=2, deterministic=True, force_col_wise=True, seed=5210,
                  lambda_l2=1., feature_pre_filter=False)
    if k > 2:
        params["num_class"] = k
    tr = lgb.Dataset(z, label=y, params=params)
    va = lgb.Dataset(v, label=yv, reference=tr, params=params)
    model = lgb.Booster(params=params, train_set=tr)
    model.add_valid(va, "V")
    past, best_idx, best_score, best_state = [], 0, None, None

    def feval(p, ds):
        count, ce = curve(p, yv)
        return [("correct", count, True), ("xent", ce, False)]

    for step in range(1, ROUNDS+1):
        finished = model.update()
        t = model.eval_valid(feval)
        n, loss = int(t[0][2]), float(t[1][2])
        need(np.isfinite(loss), "树验证损失")
        past.append([n, loss])
        if best_score is None or (n, -loss) > best_score:
            best_idx, best_score = step, (n, -loss)
            best_state = model.model_to_string()
        if finished or step-best_idx >= TREE_WAIT:
            break
    return {"kind": "tree", "state": best_state}, past, best_idx, bool(finished)


def svm_fit(name, x, y, cfg):
    if name == "ldp":
        c, g = RBF_GRID[cfg]
        mu, sd = x.mean(axis=0), x.std(axis=0)
        z = (x-mu)/np.where(sd > 1e-10, sd, 1.)
        gamma = g/max(int((sd > 1e-10).sum()), 1)
        model = SVC(C=c, kernel="rbf", gamma=gamma, cache_size=384,
                    random_state=5210).fit(z, y)
        extra = {"mu": mu, "sd": np.where(sd > 1e-10, sd, 1.)}
    else:
        model = SVC(C=KERNEL_GRID[cfg], kernel="precomputed", cache_size=384,
                    random_state=5210).fit(x, y)
        extra = {}
    need(model.fit_status_ == 0 and np.isfinite(model.dual_coef_).all(), "SVM 未收敛")
    return {"kind": name, "model": model, **extra}


def predict(state, x):
    if state["kind"] == "tree":
        model = lgb.Booster(model_str=state["state"])
        return tree_label(model.predict(x, num_threads=2))
    if state["kind"] == "ldp":
        x = (x-state["mu"])/state["sd"]
    return state["model"].predict(x).astype(np.int32)


def save_model(path, state):
    with path.open("xb") as fp:
        pickle.dump(state, fp, protocol=5)
        fp.flush()
        os.fsync(fp.fileno())
    path.chmod(0o400)
    return digest(path)


def reload_model(path, expected):
    # 只读取本人刚写入、核对过摘要的私有断点，不接收外部模型。
    with check(path, expected).open("rb") as fp:
        return pickle.load(fp)


def matrices(lib, t, o, training):
    a = statistics(t) if training else None
    b = statistics(o)
    for name in (*TREES, "ldp"):
        yield name, (a[name] if training else None), b[name]
    for name, (x, z) in kernels(lib, t, o, training).items():
        yield name, x, z


def fit_classic(name, xt, yt, xv, yv, cfg, path):
    start = time.monotonic()
    if name in TREES:
        state, past, best, exhausted = tree_fit(len(np.unique(yt)), xt, yt, xv, yv, cfg)
    else:
        state = svm_fit(name, xt, yt, cfg)
        past = [[valid_score(predict(state, xv), yv), None]]
        best, exhausted = 1, True
    pred = predict(state, xv)
    need(valid_score(pred, yv) == past[best-1][0], "树/核最佳验证指标改变")
    checksum = save_model(path, state)
    after = predict(reload_model(path, checksum), xv)
    need(np.array_equal(pred, after), "树或 SVM 重载结果不一致")
    return {"method": name, "config": cfg, "seed": 5210, "val": past, "chosen": best,
            "train_correct": valid_score(predict(state, xt), yt), "train_loss": None,
            "terminal": exhausted, "hash": checksum, "file": path.name,
            "reload": fingerprint(after), "seconds": time.monotonic()-start,
            "inputs": int(xt.shape[1])}
