"""交换一组四个二维计数，约束两个边际、和、差的直方图。"""
from functools import lru_cache
from itertools import product

from synrace.common import check
from .spec import capacity, sizes

A = ((0, 1), (2, 0), (1, 3), (3, 2))
B = ((1, 0), (3, 1), (0, 2), (2, 3))


def qualifies(task, center):
    c, r, green = center
    return 2*min(r, green) >= c if task == "F1" else min(r, green) >= 3


@lru_cache(None)
def switches(task, c, orientation):
    candidates = []
    for u, v in product(range(c-2), repeat=2):
        options = [tuple((c, r+u, g+v) for r, g in shape) for shape in (A, B)]
        difference = sum(qualifies(task, a)-qualifies(task, b)
                         for a, b in zip(*options, strict=True))
        if difference == (1 if orientation == 0 else -1):
            candidates.append((options[orientation], options[1-orientation]))
    check(candidates, f"no switch {task} {c} {orientation}")
    return tuple(candidates)


@lru_cache(None)
def background(task, c, good):
    return tuple((c, r, g) for r, g in product(range(c+1), repeat=2)
                 if qualifies(task, (c, r, g)) == good)


def centers(rng, task, split, stratum):
    m, start = stratum
    h = rng.choice(sizes(split))
    capacities = capacity(split)
    pos, neg = [], []
    for i in range(m):
        choices = switches(task, rng.choice(capacities), start if i == 0 else rng.randrange(2))
        p, n = rng.choice(choices)
        pos.extend(p)
        neg.extend(n)
    count = h//2-1-sum(qualifies(task, z) for z in neg)
    check(0 <= count <= h-4*m, "background infeasible")
    back = [rng.choice(background(task, rng.choice(capacities), i < count))
            for i in range(h-4*m)]
    return tuple(sorted(pos+back)), tuple(sorted(neg+back))


def graph(rng, task, rows):
    # 蓝色承担中性背景。根、中心和中间节点不用特权角色编码。
    depth = int(task[-1])
    x, edges = [1], []

    def append(parent, color=1):
        index = len(x)
        x.append(color)
        edges.append((parent, index))
        return index

    for c, r, g in rows:
        center = append(0)
        for value, color in ((r, 0), (g, 2)):
            base = center
            for _ in range(depth-1):
                base = append(base)
            for j in range(c):
                append(base, color+int(j >= value))
    index = list(range(len(x)))
    rng.shuffle(index)
    shuffled = [0]*len(x)
    for i, k in enumerate(index):
        shuffled[k] = x[i]
    pairs = sorted((min(index[a], index[b]), max(index[a], index[b])) for a, b in edges)
    return dict(x=shuffled, edges=pairs)
