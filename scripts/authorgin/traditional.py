"""B 的 WL 双核、局部统计 RBF SVM 和逐轮选优的 LightGBM。"""
import ctypes
import time

import lightgbm as lgb
import numpy as np
from scipy.spatial.distance import cdist
from sklearn.svm import SVC

from countgin.base import fingerprint, need, record
from countgin.classic import curve, reload_model, save_model, tree_label
from countgin.features import counts, postings
from .inputs import classic_input
from .recipes import (CLASSIC, CS, KERNELS, RBF, SCALES, SCREEN, TRAD, TREES,
                      TREE_LIMIT, TREE_WAIT, selection)


def norm(x, d, t):
    out = x.astype(np.float64)/np.sqrt(np.outer(d.astype(np.float64), t))
    need(np.isfinite(out).all() and out.min() >= 0 and out.max() <= 1+1e-10, "核范围")
    return out


def graph_kernels(lib, train, other, training):
    """每一轮在已有内积和直方图交集上累加，颜色只作整数相等判断。"""
    fn = ctypes.CDLL(str(lib)).accumulate05b
    vec = np.ctypeslib.ndpointer(np.int32, ndim=1, flags="C_CONTIGUOUS")
    mat = np.ctypeslib.ndpointer(np.int64, ndim=2, flags="C_CONTIGUOUS")
    fn.argtypes = [ctypes.c_int, ctypes.c_int]+[vec]*6+[mat, mat]
    fn.restype = None
    nt, no = len(train["ptr"])-1, len(other["ptr"])-1
    lengths = (nt, no) if training else (no,)
    results = [tuple(np.zeros((n, nt), np.int64) for _ in range(2)) for n in lengths]
    diag1, diag2 = np.zeros(nt, np.int64), np.zeros(no, np.int64)
    for r in range(5):
        left, right = train["colors"][r], other["colors"][r]
        width = int(max(left.max(), right.max()))+1
        need(0 <= min(left.min(), right.min()) and width < 10_000_000, "颜色界")
        a = counts((left, train["ptr"]), width)
        b = counts((right, other["ptr"]), width)
        for x, d in ((a, diag1), (b, diag2)):
            d += np.add.reduceat(x.data.astype(np.int64)**2, x.indptr[:-1])
        active = np.unique(a.indices)
        train_table = postings(a[:, active])
        if training:
            fn(len(active), nt, *train_table, *train_table, *results[0])
        fn(len(active), nt, *train_table, *postings(b[:, active]), *results[-1])
        if not r:
            continue
        for j, (name, t, d) in enumerate((
                ("wl", diag1, diag2),
                ("oa", (r+1)*np.diff(train["ptr"]), (r+1)*np.diff(other["ptr"])))):
            gram = None
            if training:
                gram = norm(results[0][j], t, t)
                need(np.array_equal(gram, gram.T) and np.all(gram.diagonal() == 1.), "训练核")
            yield name, r, gram, norm(results[-1][j], d, t)


def squared(x, y):
    d = cdist(x, y, metric="sqeuclidean")
    need(np.isfinite(d).all() and d.min() >= 0., "平方距离")
    return d


def standardized(x, v):
    mu, sd = x.mean(0), x.std(0)
    active = sd > 1.e-10
    scale = np.where(active, sd, 1.)
    need(active.any(), "所有列均为常量")
    z = (x-mu)/scale
    return squared(z, z), squared((v-mu)/scale, z), int(active.sum())


def matrices(lib, t, v, training, chosen=None):
    """V 与 H 用同一变换。推断无需重新计算 T×T。"""
    left, right = classic_input(t), classic_input(v)
    for features in ("local", "returns"):
        x, y = left[features], right[features]
        if training or RBF[chosen["svm"]][0] == features:
            if training:
                xx, vx, dim = standardized(x, y)
            else:
                sd = x.std(0)
                dim = int((sd > 1.e-10).sum())
                mu, scale = x.mean(0), np.where(sd > 1.e-10, sd, 1.)
                vx = squared((y-mu)/scale, (x-mu)/scale)
            for g in SCALES:
                if not training and RBF[chosen["svm"]][2] != g:
                    continue
                ids = [RBF.index((features, c, g)) for c in CS]
                yield "svm", ids, np.exp((-g/dim)*xx) if training else None, np.exp((-g/dim)*vx)
            del vx
            if training:
                del xx
        if training or TREES[chosen["tree"]][0] == features:
            yield "tree", [i for i, opt in enumerate(TREES) if opt[0] == features], x, y
    for method, depth, x, y in graph_kernels(lib, t, v, training):
        if training or KERNELS[chosen[method]][0] == depth:
            yield method, [KERNELS.index((depth, c)) for c in CS], x, y


def tree_fit(x, y, v, yv, cell):
    _, leaves, minimum = TREES[cell]
    nc = len(np.unique(y))
    opts = dict(objective="binary" if nc == 2 else "multiclass", metric="None",
                verbosity=-1, learning_rate=.05, lambda_l2=1., num_leaves=leaves,
                min_data_in_leaf=minimum, deterministic=True, seed=SCREEN, num_threads=1,
                force_col_wise=True, feature_pre_filter=False)
    if nc > 2:
        opts["num_class"] = nc
    ds = lgb.Dataset(x, label=y, params=opts)
    valid = lgb.Dataset(v, label=yv, reference=ds, params=opts)
    engine = lgb.Booster(opts, train_set=ds)
    engine.add_valid(valid, "V")

    def score(pred, _):
        correct, ce = curve(pred, yv)
        return [("correct", correct, True), ("xent", ce, False)]

    best, chosen, saved, trace = None, None, None, []
    for e in range(1, TREE_LIMIT+1):
        finished = engine.update()
        values = engine.eval_valid(score)
        hits, ce = int(values[0][2]), float(values[1][2])
        need(np.isfinite(ce), "树验证损失")
        trace.append([hits, ce])
        if best is None or (-hits, ce) < best:
            best, chosen, saved = (-hits, ce), e, engine.model_to_string()
        if finished or e-chosen >= TREE_WAIT:
            break
    return saved, trace, chosen, bool(finished)


def predict(method, model, matrix):
    if method == "tree":
        out = lgb.Booster(model_str=model).predict(matrix, num_threads=1)
        return tree_label(out).astype(np.int64)
    return model.predict(matrix).astype(np.int64)


def fit_entry(method, cell, x, y, v, yv):
    start = time.monotonic()
    if method == "tree":
        state, trace, best, finished = tree_fit(x, y, v, yv, cell)
        capped = (not finished and len(trace)-best < TREE_WAIT and len(trace) == TREE_LIMIT)
    else:
        c = TRAD[method][cell][1]
        state = SVC(C=c, kernel="precomputed", cache_size=384, random_state=SCREEN).fit(x, y)
        need(state.fit_status_ == 0 and np.isfinite(state.dual_coef_).all() and
             np.isfinite(state.intercept_).all(), "未收敛")
        trace = [[int((predict(method, state, v) == yv).sum()), 0.]]
        best, capped, finished = 1, False, True
    pred = predict(method, state, v)
    hits, tie = trace[best-1]
    need(hits == int((pred == yv).sum()), "重算与记录不一致")
    return state, dict(method=method, cell=cell, seed=SCREEN, best=best,
                       epochs=len(trace), hits=hits, loss=tie if method == "tree" else 0.,
                       capped=capped, finished=finished, seconds=time.monotonic()-start,
                       v_hash=fingerprint(pred)), trace


def fit(lib, train, valid, dest, stop=None):
    """每族所有格子跑齐才封存 V 胜者，绝不以 H 选择。"""
    dest.mkdir()
    trials = {m: {} for m in CLASSIC}
    leaders = {}
    for method, ids, x, v in matrices(lib, train, valid, True):
        for cell in ids:
            need(stop is None or not stop.exists(), "排程中断")
            need(cell not in trials[method], "重复候选")
            state, row, history = fit_entry(method, cell, x, train["y"], v, valid["y"])
            trials[method][cell] = dict(row, history=history)
            note = dest/f"{method}-{cell}.json"
            record(note, trials[method][cell])
            note.chmod(0o400)
            if method not in leaders or selection(row) < selection(leaders[method][0]):
                row["train_hits"] = int((predict(method, state, x) == train["y"]).sum())
                leaders[method] = row, state
    output = {}
    for method in CLASSIC:
        expected = list(range(len(TRAD[method])))
        need(sorted(trials[method]) == expected, "遗漏候选")
        best, state = leaders[method]
        path = dest/(method+".pkl")
        sha = save_model(path, dict(method=method, cell=best["cell"], model=state))
        best_row = dict(best, weights=sha, file=path.name)
        output[method] = dict(selected=best_row, rows=[trials[method][i] for i in expected])
    restored = infer(lib, train, valid, dest, {m: output[m]["selected"] for m in CLASSIC})
    for method in CLASSIC:
        need(output[method]["selected"]["v_hash"] == fingerprint(restored[method]),
             "传统模型重载不一致")
    return output


def infer(lib, train, other, dest, entries):
    selected = {k: v["cell"] for k, v in entries.items()}
    predictions = {}
    for method, ids, _, x in matrices(lib, train, other, False, selected):
        entry = entries[method]
        need(entry["file"] == method+".pkl" and entry["cell"] in ids and method not in predictions,
             "所选特征与登记不符")
        state = reload_model(dest/entry["file"], entry["weights"])
        need(state["method"] == method and state["cell"] == entry["cell"], "模型错配")
        predictions[method] = predict(method, state["model"], x)
    need(set(predictions) == set(CLASSIC), "未预测所有传统模型")
    return predictions
