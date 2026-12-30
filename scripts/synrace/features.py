"""通用局部特征及 WL 子树核。训练库外的颜色只可影响本图的自范数。"""
from collections import Counter

import numpy as np
from scipy import sparse

from .common import check


def adj(g):
    a = [[] for _ in g["x"]]
    for i, j in g["edges"]:
        a[i].append(j)
        a[j].append(i)
    return a


def stat_one(g):
    x = np.asarray(g["x"], dtype=np.int64)
    a, b = np.asarray(g["edges"], dtype=np.int64).T
    row, col = np.r_[a, b], np.r_[b, a]
    degree = np.bincount(row, minlength=len(x))
    graph = sparse.csr_matrix((np.ones(len(row)), (row, col)), shape=(len(x), len(x)))
    start = np.column_stack((np.eye(4)[x], np.eye(16)[np.minimum(degree, 16)-1]))
    values, bins = [start], [start.astype(np.int64)]
    sums, means = start, start
    for _ in range(3):
        sums = graph @ sums
        means = np.clip((graph @ means) / degree[:, None], 0., 1.)
        values.extend((sums, means))
        bins.extend((np.minimum(sums, 16).astype(np.int64),
                     np.rint(np.round(16*means, 10)).astype(np.int64)))
    v = np.hstack(values)
    tags = np.hstack(bins) + 17*np.arange(v.shape[1])
    hist = np.bincount(tags.ravel(), minlength=17*v.shape[1]).reshape(-1, 17)
    features = np.column_stack((hist, v.min(0), v.max(0), v.mean(0), v.std(0)))
    check(features.shape == (140, 21) and np.isfinite(features).all(), "stat features")
    return features.ravel()


def stats(graphs):
    return np.stack([stat_one(g) for g in graphs])


def wl_features(graphs, degree, height, vocabulary=None):
    """按层建立无碰撞元组词典；负编号只在同图同层内有效。"""
    train = vocabulary is None
    if train:
        vocabulary = [{} for _ in range(height+1)]
    check(len(vocabulary) == height+1, "vocabulary depth")
    a = [adj(g) for g in graphs]
    labels = [[(x, len(left[i])) if degree else x for i, x in enumerate(g["x"])]
              for g, left in zip(graphs, a, strict=True)]
    matrices, norms = [], []
    for level in range(height+1):
        table = vocabulary[level]
        cols, data, ptr, norm = [], [], [0], []
        for j, left in enumerate(a):
            prev = labels[j]
            new = []
            local = {}
            for i, nbr in enumerate(left):
                key = prev[i] if level == 0 else (prev[i], tuple(sorted(prev[k] for k in nbr)))
                if train:
                    tag = table.setdefault(key, len(table))
                elif key in table:
                    tag = table[key]
                else:
                    tag = local.setdefault(key, -1-len(local))
                new.append(tag)
            counts = Counter(new)
            labels[j] = new
            for tag, qty in counts.items():
                if tag >= 0:
                    cols.append(tag)
                    data.append(qty)
            ptr.append(len(cols))
            norm.append(sum(qty*qty for qty in counts.values()))
        block = sparse.csr_matrix((np.array(data, dtype=float),
                                   np.array(cols, dtype=np.int64), np.array(ptr)),
                                  shape=(len(graphs), len(table)))
        block.sort_indices()
        matrices.append(block)
        norms.append(np.array(norm, dtype=float))
    return matrices, norms, vocabulary


def stacked(wl, h):
    a, norm, vocab = wl
    return sparse.hstack(a[:h+1], format="csr"), np.sum(norm[:h+1], axis=0), vocab[:h+1]


def wl_gram(left, right, a, b, cosine):
    raw = (left @ right.T).toarray()
    if cosine:
        return raw / np.sqrt(a[:, None] * b[None, :])
    return raw / b.mean()


def train_stats(x, depth):
    sub = x[:, :(1+2*depth)*20*21]
    mu, sd = sub.mean(0), sub.std(0)
    keep = sd > 1.e-10
    check(keep.any(), "constant training data")
    return dict(end=sub.shape[1], cols=keep, mu=mu[keep], sd=sd[keep])


def standard(x, spec):
    return (x[:, :spec["end"]][:, spec["cols"]]-spec["mu"])/spec["sd"]


def local_gram(a, b, gamma):
    dot = a @ b.T
    if gamma is None:
        return dot / a.shape[1]
    d = np.sum(a*a, axis=1)[:, None] + np.sum(b*b, axis=1)[None, :] - 2*dot
    return np.exp(-np.maximum(d, 0) * gamma / a.shape[1])
