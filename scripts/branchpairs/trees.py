"""构造、从无序图重建以及归纳证明的有限核查。"""
from collections import Counter
from itertools import product

import numpy as np
from scipy import sparse

from jointcount.features import joint_one
from jointcount.generate import A, B
from synrace.common import check
from synrace.features import adj, stat_one

LOW, HIGH = tuple(range(3, 8)), tuple(range(8, 13))


def good(row):
    return int(row[0] >= 5 and row[1] >= 10)


def blocks():
    out = [[], []]
    for u, v in product((3, 4), (8, 9)):
        pair = [tuple((r+u, g+v) for r, g in block) for block in (A, B)]
        diff = sum(map(good, pair[0]))-sum(map(good, pair[1]))
        if abs(diff) == 1:
            index = int(diff < 0)
            out[index].append((pair[index], pair[1-index]))
    check(all(out), "one-sided")
    return out


BLOCKS = blocks()
POOL = [[row for row in product(LOW, HIGH) if good(row) == value] for value in (0, 1)]


def draw(rng, split, changes, side):
    h = rng.choice((22, 24, 26) if split == "larger" else (14, 16, 18))
    left, right = [], []
    for i in range(changes):
        orient = side if not i else rng.randrange(2)
        if split == "swap":
            lo, hi = 3+orient, rng.randint(5, 7)
            a, b = rng.randint(8, 9), rng.randint(10, 12)
            p, n = ((hi, b), (lo, a)), ((hi, a), (lo, b))
        else:
            p, n = rng.choice(BLOCKS[orient])
        left.extend(p)
        right.extend(n)
    need = h//2-1-sum(map(good, right))
    check(0 <= need <= h-len(left), "background")
    rest = [rng.choice(POOL[int(i < need)]) for i in range(h-len(left))]
    return tuple(sorted(left+rest)), tuple(sorted(right+rest))


def graph(rng, rows):
    links = []

    def new(parent):
        v = len(links)+1
        links.append((parent, v))
        return v

    for row in rows:
        center = new(0)
        for size in row:
            fork = new(new(new(center)))
            for _ in range(size):
                new(fork)
    indices = list(range(len(links)+1))
    rng.shuffle(indices)
    edges = sorted(tuple(sorted((indices[u], indices[v]))) for u, v in links)
    return dict(x=[0]*len(indices), edges=edges)


def recover(graph, split):
    v, edges = graph["x"], graph["edges"]
    n = len(v)
    check(set(v) == {0} and len(edges) == len(set(map(tuple, edges))) == n-1
          and all(0 <= i < j < n for i, j in edges), "simple candidate")
    a = adj(graph)
    deg = [len(ns) for ns in a]
    root, = [i for i in range(n) if deg[i] >= 14]
    check(deg[root] in ((22, 24, 26) if split == "larger" else (14, 16, 18)), "h")
    visited = {root}

    def visit(i, parent):
        check(i not in visited and parent in a[i], "cycle")
        visited.add(i)
        return [k for k in a[i] if k != parent]

    rows = []
    for center in a[root]:
        arms = visit(center, root)
        check(len(arms) == 2, "missing arm")
        sizes = []
        for i in arms:
            j, = visit(i, center)
            fork, = visit(j, i)
            leaves = visit(fork, j)
            for k in leaves:
                check(not visit(k, fork), "nonterminal")
            sizes.append(len(leaves))
        r, g = sorted(sizes)
        check(3 <= r <= 7 < g <= 12, "fork size")
        rows.append((r, g))
    check(len(visited) == n, "not connected")
    q = sum(a > 4 and b > 9 for a, b in rows)
    return tuple(sorted(rows)), q, (Counter(deg), Counter(tuple(sorted((deg[i], deg[j])))
                                                         for i, j in edges))


def separating_round(left, right):
    labels = [g["x"] for g in (left, right)]
    graphs = [adj(g) for g in (left, right)]
    for i in range(5):
        if Counter(labels[0]) != Counter(labels[1]):
            return i
        book = {}
        for j, (v, pairs) in enumerate(zip(labels, graphs, strict=True)):
            nxt = []
            for k, neighbors in enumerate(pairs):
                key = v[k], tuple(sorted(v[a] for a in neighbors))
                nxt.append(book.setdefault(key, len(book)))
            labels[j] = nxt
    return None


def degree_features(g):
    n = len(g["x"])
    a, b = np.asarray(g["edges"], dtype=np.int64).T
    src, dst = np.r_[a, b], np.r_[b, a]
    adj = sparse.csr_matrix((np.ones(len(src), dtype=np.int64), (src, dst)), shape=(n, n))
    v = np.eye(16, dtype=np.int64)[np.minimum(16, np.bincount(src))-1]
    out = []
    for _ in range(3):
        v = adj@v
        out.append((v.T@v).reshape(-1))
    return np.stack(out)


def stable_features(g):
    """先用整数表示三跳均值，逐列排序后才转成浮点摘要。每张图单独算。"""
    a, b = np.asarray(g["edges"], dtype=np.int64).T
    src, dst = np.r_[a, b], np.r_[b, a]
    n = len(g["x"])
    graph = sparse.csr_matrix((np.ones(len(src), dtype=np.int64), (src, dst)), shape=(n, n))
    deg = np.bincount(src)
    q = int(np.lcm.reduce(deg))
    check(0 < q <= 720720 and np.all(q % deg == 0) and int(deg.max()) <= 26, "integer bounds")
    count = np.column_stack((np.eye(4, dtype=np.int64)[g["x"]],
                             np.eye(16, dtype=np.int64)[np.minimum(deg, 16)-1]))
    num, den = count, 1
    blocks, scales = [count], [1]
    for _ in range(3):
        count = graph@count
        num = (graph@num)*(q//deg)[:, None]
        den *= q
        check(0 <= num.min() and num.max() <= den, "integer mean overflow")
        blocks.extend((count, num))
        scales.extend((1, den))
    exact = np.sort(np.hstack(blocks), axis=0)
    v = exact / np.repeat(np.array(scales, dtype=np.int64), 20)
    bins = np.minimum(v, 16).astype(np.int64)
    for j in (40, 80, 120):
        bins[:, j:j+20] = np.rint(np.round(16*v[:, j:j+20], 10)).astype(np.int64)
    tags = bins+17*np.arange(140)
    hist = np.bincount(tags.ravel(), minlength=17*140).reshape(-1, 17)
    features = np.column_stack((hist, v[0], v[-1], v.mean(0), v.std(0))).ravel()
    return features, q, exact


def single(graphs):
    return np.round(np.stack([stable_features(g)[0] for g in graphs]), 7)


def audit(left, right, split, changes, evidence=None):
    p, pn, pq = recover(left, split)
    n, nn, nq = recover(right, split)
    check(pq == nq and len(p) == len(n) and nn == len(n)//2-1 and pn == nn+changes,
          "structural alignment or target")
    for f in (lambda r, g: r, lambda r, g: g, *(() if split == "swap" else
                                             (lambda r, g: r+g, lambda r, g: r-g))):
        check(Counter(f(*t) for t in p) == Counter(f(*t) for t in n), "marginals")
    check(separating_round(left, right) == 4, "wrong WL depth")
    x, y = stat_one(left), stat_one(right)
    error = float(np.abs(x-y).max())
    xx, qx, nx = stable_features(left)
    yy, qy, ny = stable_features(right)
    drift = float(max(np.abs(xx-x).max(), np.abs(yy-y).max()))
    check(qx == qy and np.array_equal(nx, ny) and np.array_equal(xx, yy)
          and np.array_equal(np.round(xx, 7), np.round(yy, 7)) and drift < 1e-9,
          "exact integer statistics")
    if evidence is not None:
        evidence["rounding_splits"] += int(not np.array_equal(np.round(x, 7), np.round(y, 7)))
        evidence["worst_change"] = max(evidence["worst_change"], drift)
        evidence["max_q"] = max(evidence["max_q"], qx)
    check(error < 1e-9
          and np.array_equal(x.reshape(-1, 21)[:, :17], y.reshape(-1, 21)[:, :17])
          and np.array_equal(joint_one(left), joint_one(right)), "old statistical separation")
    changed = np.flatnonzero(np.any(degree_features(left) != degree_features(right), axis=1))
    check(len(changed) == 1 and changed[0] == 2, "degree pair features")
    return p, n, error
