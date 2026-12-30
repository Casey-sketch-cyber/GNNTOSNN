"""05d 的配对构图。纯标准库；文件只由服务器入口写出。"""
from random import Random


def _shift(d):
    return [d, d + 3, d + 3], [d + 1, d + 1, d + 4]


def _background(rng, n, passing, mode):
    """含两个极值干扰组，均从各自的名额中扣除。"""
    limit = 5 if mode == "B" else 15
    if not 0 < passing < n:
        raise ValueError("no room for both extreme groups")
    rows = [(limit, 0), (limit, limit)]
    for i in range(n - 2):
        width = rng.randint(2, limit)
        cut = (width + 1) // 2 if mode == "R" else 2
        hits = rng.randint(cut, width) if i < passing - 1 else rng.randrange(cut)
        rows.append((width, hits))
    return rows


def _colored(rng, mode, h, variant):
    """返回 (容量, 正例红数, 负例红数) 的行，位置不会写进图。"""
    scale, flip = divmod(variant, 2)
    if mode == "M":
        q, a = [(2, 5), (2, 6), (2, 7), (3, 5)][scale]
        large, small = q * a, a
        d = flip
        target = h // 2 - (6 if flip else 4)
    else:
        large, small, base = [(7, 6, 0), (8, 6, 0), (9, 7, 1), (10, 8, 1)][scale]
        q = 1
        d = base + 2 * flip
        target = h // 2 - (4 if flip else 2)
    x, y = _shift(d)
    if flip:
        x, y = y, x
    rows = [(large, q * u, q * v) for u, v in zip(y, x)]
    rows.extend((small, u, v) for u, v in zip(x, y))
    rows.extend((w, z, z) for w, z in _background(rng, h - 6, target, mode))
    return rows


def _branches(rng, h, variant):
    """长短支路位置与环的起点无关。两个长度版本共用同一张分配表。"""
    x, y = _shift(variant)
    if variant:
        x, y = y, x
    rng.shuffle(x)
    rng.shuffle(y)
    rows = [(5, u, v) for u, v in zip(x, y)]
    bg = _background(rng, h - 3, h // 2 - 2 - variant, "B")
    rows.extend((w, z, z) for w, z in bg)
    rng.shuffle(rows)
    return rows


def _ring_key(widths):
    rev = widths[::-1]
    return min(v[i:] + v[:i] for v in (widths, rev) for i in range(len(v)))


def templates(mode, split, pairs, sizes, seed, seen):
    """重复模板只重抽同一变体，变体数量在生成前已固定。"""
    rng = Random(f"{seed}|template|{mode}|{split}")
    n = 2 if mode == "B" else 8
    if pairs <= 0 or pairs % n:
        raise ValueError("unbalanced design")
    strata = list(range(n)) * (pairs // n)
    rng.shuffle(strata)
    result = []
    for _ in range(100_000):
        variant = strata[len(result)]
        h = rng.choice(sizes)
        if mode == "B":
            rows = _branches(rng, h, variant)
            tag = _ring_key(tuple(w for w, _, _ in rows))
        else:
            rows = _colored(rng, mode, h, variant)
            tag = tuple(sorted(w for w, _, _ in rows))
        if tag in seen:
            continue
        seen.add(tag)
        result.append(rows)
        if len(result) == pairs:
            return result
    raise RuntimeError("template proposal limit reached")


def _encode(colors, edges, rng):
    order = list(range(len(colors)))
    rng.shuffle(order)
    x = [0] * len(colors)
    for i, label in enumerate(colors):
        x[order[i]] = label
    pairs = [sorted((order[i], order[j])) for i, j in edges]
    return {"x": x, "edges": sorted(pairs)}


def _members(groups, rng):
    colors = [3] + [0] * len(groups)
    edges = []
    for hub, (size, count) in enumerate(groups, start=1):
        for j in range(size):
            node = len(colors)
            colors.append(1 if j < count else 2)
            edges.extend(((hub, node), (0, node)))
    return _encode(colors, edges, rng)


def _arms(groups, depth, rng):
    cursor = h = len(groups)
    edges = [(i, (i + 1) % h) for i in range(h)]
    for hub, (size, count) in enumerate(groups):
        for j in range(size):
            tail = hub
            for _ in range(depth - 1 + (j < count)):
                edges.append((tail, cursor))
                tail = cursor
                cursor += 1
    return _encode([0] * cursor, edges, rng)


def main_pairs(task, split, tables, seed):
    rng = Random(f"{seed}|nodes|{task}|{split}")
    for rows in tables:
        pair = []
        for column in (1, 2):
            groups = [(row[0], row[column]) for row in rows]
            if task in ("M", "R"):
                graph = _members(groups, rng)
            else:
                graph = _arms(groups, int(task[1]), rng)
            pair.append(graph)
        yield pair


def controls(seed):
    """只用于边界检查。按二分图在前排列，再统一打散。"""
    rng = Random(f"{seed}|regular")
    for k in range(3, 15):
        prism = [(base + i, base + (i + 1) % k)
                 for base in (0, k) for i in range(k)]
        ladder = [(i, (i + 1) % (2 * k)) for i in range(2 * k)]
        rungs = [(i, i + k) for i in range(k)]
        pair = [_encode([0] * (2 * k), e + rungs, rng) for e in (prism, ladder)]
        yield pair[::-1] if k % 2 else pair


def shuffled(pairs, seed, task, split):
    """模型输入、标签与配对表分开。配对表不编码正负顺序。"""
    docs = []
    for i, (pos, neg) in enumerate(pairs):
        docs.extend(((pos, 1, i), (neg, 0, i)))
    Random(f"{seed}|order|{task}|{split}").shuffle(docs)
    idx = [[] for _ in range(len(docs) // 2)]
    for row, (_, _, i) in enumerate(docs):
        idx[i].append(row)
    return [g for g, _, _ in docs], [y for _, y, _ in docs], sorted(idx)
