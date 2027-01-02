"""按图计算无自环的邻接幂与双通道直方图，不使用类别规则或任何配对信息。"""
from itertools import combinations

import numpy as np
from scipy import sparse

from synrace.common import check
from synrace.features import stats

CROSS = tuple(combinations(range(4), 2))
DIM = len(CROSS)*17*17


def simple(graphs):
    return np.round(stats(graphs), 7)


def joint_one(g):
    a, b = np.asarray(g["edges"], dtype=np.int64).T
    n = len(g["x"])
    adj = sparse.csr_matrix((np.ones(2*len(a), np.int64), (np.r_[a, b], np.r_[b, a])),
                            shape=(n, n))
    x = np.eye(4, dtype=np.int64)[g["x"]]
    rows = []
    for _ in range(3):
        x = adj@x
        clipped = np.minimum(x, 16)
        rows.append(np.concatenate([np.bincount(17*clipped[:, i]+clipped[:, j], minlength=289)
                                    for i, j in CROSS]))
    out = np.stack(rows)
    check(out.shape == (3, DIM) and np.all(out.sum(1) == 6*n), "joint feature mass")
    return out


def joint(graphs):
    return sparse.vstack([sparse.csr_matrix(joint_one(g).reshape(1, -1).astype(float))
                          for g in graphs], format="csr")
