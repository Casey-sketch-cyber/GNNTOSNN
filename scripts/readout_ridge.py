"""两方向共用的多输出岭回归。选择和重拟合都只接收 R。"""
import hashlib

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from gin_noise import require

GRID = (.0001, .001, .01, .1, 1., 10.)
LINEAR = ("m0", "branches", "sum", "separate")
NEIGHBOR = ("B", "T", "P")


def design(cache, name):
    m = cache["means"]
    require(m.ndim == 3 and m.shape[1:] == (5, 146), "均值输入形状错误")
    if name == "m0":
        return m[:, 0]
    if name == "branches":
        return m[:, 1:].sum(axis=1, dtype=np.float64)
    if name == "sum":
        return m.sum(axis=1, dtype=np.float64)
    flat = m.reshape(len(m), -1)
    if name == "separate":
        return flat
    require(name in NEIGHBOR, "没有登记这种探针")
    edge = cache["edge"]
    require(edge.shape == (len(m), 4, 11, 146), "同拍归约形状错误")
    xs = [flat, edge[:, 1:, :7].reshape(len(m), -1)]
    if name != "B":
        # 通道 8、9 仅为敏感性，第一层仅诊断。
        xs.append(edge[:, 1:, 7 if name == "T" else 10].reshape(len(m), -1))
    return np.concatenate(xs, axis=1)


def moments(x, y):
    require(len(x) == len(y) and x.ndim == 2 and y.shape == (len(x),)
            and np.isfinite(x).all() and y.dtype == np.int64 and y.min() >= 0 and y.max() < 10,
            "岭输入异常")
    z = np.array(x, dtype=np.float64, order="C", copy=True)
    mean, rate = z.mean(axis=0), np.eye(10)[y].mean(axis=0)
    z -= mean
    sd = np.sqrt(np.einsum("ij,ij->j", z, z)/len(z))
    scale = np.divide(1., sd, out=np.zeros_like(sd), where=sd > 1.e-12)
    z *= scale
    gram = z.T@z
    gram /= len(z)
    target = z.T@(np.eye(10)[y]-rate)/len(z)
    return (mean, scale, rate), gram, target


def solve(terms, penalty):
    (mean, scale, rate), gram, target = terms
    require(penalty in GRID, "惩罚项在网格之外")
    regularized = np.array(gram, order="F", copy=True)
    regularized.ravel(order="F")[::1+len(gram)] += penalty
    weights = cho_solve(cho_factor(regularized, lower=True, overwrite_a=True), target)
    require(np.isfinite(weights).all(), "岭系数非有限")
    return dict(mean=mean, scale=scale, rate=rate, weights=weights)


def logits(model, x):
    z = (x-model["mean"])*model["scale"]
    scores = z@model["weights"]+model["rate"]
    require(np.isfinite(scores).all(), "岭预测非有限")
    return scores


def hits(model, x, y):
    return logits(model, x).argmax(axis=1) == y


def fingerprint(model):
    h = hashlib.sha256()
    for k, value in sorted(model.items()):
        h.update(str((k, value.dtype.str, value.shape)).encode("ascii"))
        h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()


def choose(correct):
    require(len(correct) == len(GRID) and all(type(k) is int and k >= 0 for k in correct),
            "岭选择缺少候选")
    return max(zip(correct, GRID, strict=True))[1]


def fit(x, y, learn, select):
    require(len(learn) and len(select) and np.array_equal(
        np.sort(np.concatenate([learn, select])), np.arange(len(y))), "岭内部分割不完整")
    train = moments(x[learn], y[learn])
    held = x[select]
    counts = [int(hits(solve(train, p), held, y[select]).sum()) for p in GRID]
    best = choose(counts)
    del train, held
    model = solve(moments(x, y), best)
    return model, dict(features=x.shape[1], used=int(np.count_nonzero(model["scale"])),
                       penalties=list(GRID), correct=counts, selected=best,
                       boundary=best in (GRID[0], GRID[-1]), fingerprint=fingerprint(model))


def centered(scores, m0, mean, matrix, y):
    """固定直达贡献，仍保留连续输入经各分支的间接影响。"""
    delta = (m0-mean)@matrix
    before, after = scores.argmax(axis=1), (scores-delta).argmax(axis=1)
    changed = before != after
    gain = int(((after == y) & changed).sum())
    loss = int(((before == y) & changed).sum())
    require(np.isfinite(delta).all() and int((after == y).sum()) == int((before == y).sum())+gain-loss,
            "固定 m0 后改判异常")
    return (after == y), dict(before=int((before == y).sum()), after=int((after == y).sum()),
                              gain=gain, loss=loss, changed=int(changed.sum()))
