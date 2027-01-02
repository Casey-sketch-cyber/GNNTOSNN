"""验收只接收重新编号后的图，不信任生成顺序、角色与正负标记。"""
from collections import Counter

import numpy as np

from synrace.common import check
from synrace.features import adj, stat_one
from .features import joint_one
from .spec import capacity, sizes


def recover(task, split, graph):
    x, edges = graph["x"], graph["edges"]
    n = len(x)
    check(all(type(c) is int and c in range(4) for c in x), "unknown color")
    check(len(edges) == n-1 and len(set(map(tuple, edges))) == n-1 and
          all(0 <= i < j < n for i, j in edges), "not a simple tree candidate")
    a = adj(graph)
    d = list(map(len, a))
    roots = [i for i in range(n) if d[i] >= 14 and all(d[j] > 1 for j in a[i])]
    check(len(roots) == 1 and d[roots[0]] in sizes(split), "root")
    root = roots[0]
    seen = {root}
    rows = []
    for u in a[root]:
        check(u not in seen, "repeated center")
        seen.add(u)
        level, previous = [u], {root}
        for k in range(int(task[-1])):
            if k and k < int(task[-1]):
                check(len(level) == 2, "arm count")
            nxt = []
            for node in level:
                check(x[node] == 1, "non-leaf color")
                nxt.extend(i for i in a[node] if i not in previous)
            check(len(nxt) == len(set(nxt)) and seen.isdisjoint(nxt), "cycle")
            seen.update(nxt)
            previous, level = set(level), nxt
        c = len(level)//2
        check(c in capacity(split) and len(level) == 2*c and all(d[i] == 1 for i in level),
              "terminal or capacity")
        if task in ("C2", "C3"):
            branches = [set(a[node]).intersection(level) for node in previous]
            check(sorted(sorted(set(x[i]//2 for i in group)) for group in branches) == [[0], [1]]
                  and all(len(group) == c for group in branches), "mixed branch")
            check(all(d[v] == (2 if task == "C3" else c+1) for v in a[u] if v != root),
                  "branch junction degree")
        colors = Counter(x[v] for v in level)
        check(colors[0]+colors[1] == colors[2]+colors[3] == c, "bank sizes")
        rows.append((c, colors[0], colors[2]))
    check(x[root] == 1 and len(seen) == n, "unconnected vertex")
    needed = [((c+1)//2 if task == "F1" else 3) for c, _, _ in rows]
    qty = sum(r >= t and g >= t for (_, r, g), t in zip(rows, needed, strict=True))
    return tuple(sorted(rows)), qty, (Counter(zip(x, d, strict=True)),
                                      Counter(tuple(sorted((d[i], d[j]))) for i, j in edges))


def first_wl(left, right):
    """两图共用完整的元组词典，碰撞时按 Python 元组逐项比较。"""
    labels = [left["x"], right["x"]]
    graphs = [adj(left), adj(right)]
    for depth in range(4):
        if Counter(labels[0]) != Counter(labels[1]):
            return depth
        table = {}
        output = []
        for graph, colors in zip(graphs, labels, strict=True):
            row = []
            for i, nbr in enumerate(graph):
                key = (colors[i], tuple(sorted(colors[j] for j in nbr)))
                row.append(table.setdefault(key, len(table)))
            output.append(row)
        labels = output
    return None


def signature(rows):
    projections = [Counter((c, f(r, g)) for c, r, g in rows)
                   for f in (lambda r, g: r, lambda r, g: g,
                             lambda r, g: r+g, lambda r, g: r-g)]
    moments = [sum((r**i)*(g**j) for c, r, g in rows if c == position)
               for position in range(4, 12) for i in range(4) for j in range(4-i)]
    return projections, moments


def pair(task, split, left, right, changes):
    p, n, a = recover(task, split, left)
    q, m, b = recover(task, split, right)
    check(n-m == changes and m == len(p)//2-1 and n >= len(p)//2 and p != q, "truth")
    check(a == b and signature(p) == signature(q), "marginal mismatch")
    check(first_wl(left, right) == int(task[-1]), "1-WL distance")
    l, r = stat_one(left), stat_one(right)
    gap = float(np.abs(l-r).max())
    check(gap < 1e-9 and np.array_equal(l.reshape(-1, 21)[:, :17], r.reshape(-1, 21)[:, :17]),
          "old histogram mismatch")
    check(np.array_equal(np.round(l, 7), np.round(r, 7)), "rounded statistics mismatch")
    diff = np.flatnonzero(np.any(joint_one(left) != joint_one(right), axis=1))
    check(len(diff) and diff[0]+1 == int(task[-1]), "joint histogram failed")
    return p, q, gap
