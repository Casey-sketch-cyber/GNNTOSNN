"""只用落盘内容还原标签和图对，独立于构造器。"""
from collections import Counter, defaultdict
from fractions import Fraction


def require(truth, message):
    if not truth:
        raise ValueError(message)


def adjacency(graph):
    require(type(graph) is dict and set(graph) == {"x", "edges"}, "input fields")
    x, edges = graph["x"], graph["edges"]
    require(type(x) is list and 0 < len(x) <= 500, "graph size")
    require(all(type(c) is int and c in range(4) for c in x), "node colors")
    require(type(edges) is list, "edge list")
    adj = [set() for _ in x]
    previous = [-1, -1]
    for edge in edges:
        require(type(edge) is list and len(edge) == 2 and
                all(type(v) is int for v in edge), "edge format")
        u, v = edge
        require(0 <= u < v < len(x) and edge > previous, "edge order or range")
        adj[u].add(v)
        adj[v].add(u)
        previous = edge
    visited = {0}
    todo = [0]
    while todo:
        new = adj[todo.pop()] - visited
        todo.extend(new)
        visited.update(new)
    require(len(visited) == len(x), "disconnected")
    return adj


def first_wl(adj, colors, limit):
    """两图共用一张字典，比较无碰撞的元组，逐轮重编号。"""
    current = colors
    for depth in range(limit + 1):
        if Counter(current[0]) != Counter(current[1]):
            return depth
        if depth == limit:
            break
        table = {}
        nxt = []
        for graph, labels in zip(adj, current):
            updated = []
            for i, neighbors in enumerate(graph):
                signature = (labels[i], tuple(sorted(labels[j] for j in neighbors)))
                updated.append(table.setdefault(signature, len(table)))
            nxt.append(updated)
        current = nxt
    return None


def _stats(graph, adj):
    d = list(map(len, adj))
    return (len(d), len(graph["edges"]), Counter(zip(graph["x"], d)),
            Counter((min(d[a], d[b]), max(d[a], d[b])) for a, b in graph["edges"]))


def _groups(x, adj):
    hubs = {i for i, c in enumerate(x) if c == 0}
    members = {i for i, c in enumerate(x) if c in (1, 2)}
    require(x.count(3) == 1, "common connector")
    root = x.index(3)
    require(adj[root] == members, "connector membership")
    require(all(len(adj[i]) == 2 and len(adj[i] & hubs) == 1 for i in members),
            "member belongs to one group")
    require(all(adj[i] <= members and 2 <= len(adj[i]) <= 15 for i in hubs),
            "group membership")
    return tuple(sorted((len(adj[i]), sum(x[j] == 1 for j in adj[i])) for i in hubs))


def _cycle(rows):
    """枚举任一环起点和两个方向。"""
    for v in (rows, rows[::-1]):
        for i in range(len(rows)):
            yield v[i:] + v[:i]


def _hubs(x, adj, depth):
    require(set(x) == {0}, "branch colors")
    hubs = {i for i, neighbors in enumerate(adj) if len(neighbors) > 2}
    require(len(hubs) >= 3, "no ring")
    require(all(len(adj[i] & hubs) == 2 and 4 <= len(adj[i]) <= 7 for i in hubs),
            "hub degree")
    first = min(hubs)
    cur, prev = first, -1
    visited = set()
    rows = []
    while cur not in visited:
        visited.add(cur)
        lengths = []
        for arm in adj[cur] - hubs:
            u, v, steps = cur, arm, 1
            while True:
                require(v not in visited and v not in hubs, "arm collision")
                visited.add(v)
                after = adj[v] - {u}
                if not after:
                    break
                require(len(after) == 1, "forked arm")
                u, v = v, next(iter(after))
                steps += 1
            require(steps in (depth - 1, depth), "arm length")
            lengths.append(steps)
        rows.append((len(lengths), lengths.count(depth)))
        prev, cur = cur, min((adj[cur] & hubs) - {prev})
    require(cur == first and len(visited) == len(x), "ring coverage")
    return tuple(rows)


def _moments(profile):
    by_size = defaultdict(list)
    for n, r in profile:
        by_size[n].append(r)
    return {n: (len(v), sum(v), sum(t*t for t in v)) for n, v in by_size.items()}


def _excess(a, b):
    return tuple(sorted((Counter(a) - Counter(b)).elements()))


def _signature(pos, neg, task):
    """与规格表逐项匹配。样本内任意顺序，额外组的相同项自动抵消。"""
    pa, pb = _excess(pos, neg), _excess(neg, pos)
    if task == "M":
        require(sorted(Fraction(r, w) for w, r in pos) ==
                sorted(Fraction(r, w) for w, r in neg), "fraction multiset")
    if task == "R":
        require(sorted(r for _, r in pos) == sorted(r for _, r in neg),
                "absolute-count multiset")
    colored = task in ("M", "R")
    if colored:
        require((15, 0) in pos and (15, 15) in pos and
                (15, 0) in neg and (15, 15) in neg, "extreme background")
    else:
        # 至少一种环对齐与两份焦点外的逐项匹配相容。
        def aligns(other):
            discrepant = [(u, v) for u, v in zip(pos, other) if u != v]
            if len(discrepant) != 3 or not all(x[0] == y[0] == 5 for x, y in discrepant):
                return False
            fixed = [u for u, v in zip(pos, other) if u == v]
            return (5, 0) in fixed and (5, 5) in fixed
        require(any(aligns(other) for other in _cycle(neg)), "ring alignment")
    t = len(pos) // 2
    if task == "R":
        eligible = lambda n, r: 2*r >= n
    else:
        eligible = lambda n, r: r >= 2
    n_pass = tuple(sum(eligible(*z) for z in rows) for rows in (pos, neg))
    require(n_pass[0] >= t > n_pass[1], "labels disagree with rule")
    require(len(pa) == len(pb) == (6 if colored else 3), "focal group count")
    if task == "M":
        blocks = [(10, 5), (12, 6), (14, 7), (15, 5)]
    elif task == "R":
        blocks = [(7, 6), (8, 6), (9, 7), (10, 8)]
    else:
        blocks = [(5, 5)]
    for block, (hi, lo) in enumerate(blocks):
        for sign in (0, 1):
            offset = (int(hi > 8) + 2*sign) if task == "R" else sign
            x, y = (offset, offset + 3, offset + 3), (offset + 1, offset + 1, offset + 4)
            small, large = (y, x) if sign else (x, y)
            if colored:
                scale = hi // lo if task == "M" else 1
                a = tuple((lo, v) for v in small) + tuple((hi, v*scale) for v in large)
                b = tuple((lo, v) for v in large) + tuple((hi, v*scale) for v in small)
                expected = ((t+1, t-1) if task == "R" or not sign else (t, t-1))
            else:
                a, b = tuple((5, v) for v in small), tuple((5, v) for v in large)
                expected = (t, t-1)
            if pa == a and pb == b:
                require(n_pass == expected, "background pass quota")
                if colored:
                    common = Counter(pos) & Counter(neg)
                    require(common[15, 0] and common[15, 15], "missing shared extreme")
                return str(2*block + sign)
    raise ValueError("unexpected focal counts")


def _cube(rows, task):
    return sum((Fraction(r, w) if task == "R" else r)**3 for w, r in rows)


def verify_pair(task, pos, neg, sizes):
    """返回无身份模板键、仅用于核验的布局、变体和配平差。"""
    docs = (pos, neg)
    adj = list(map(adjacency, docs))
    require(_stats(pos, adj[0]) == _stats(neg, adj[1]), "graph invariants")
    depth = {"M": 1, "R": 1, "B2": 2, "B3": 3}[task]
    if depth == 1:
        a, b = [_groups(doc["x"], g) for doc, g in zip(docs, adj)]
        template = tuple(n for n, _ in a)
        shape = None
    else:
        a, b = [_hubs(doc["x"], g, depth) for doc, g in zip(docs, adj)]
        template = min(_cycle(tuple(n for n, _ in a)))
        shape = min(_cycle(a)), min(_cycle(b))
    require(len(a) == len(b) and len(a) in sizes, "out-of-partition group count")
    require(_moments(a) == _moments(b), "per-capacity first and second moments")
    variant = _signature(a, b, task)
    wl = first_wl(adj, [pos["x"], neg["x"]], depth)
    require(wl == depth, "unexpected first WL separation")
    return template, shape, variant, _cube(a, task) - _cube(b, task), wl


def _bipartite(adj):
    sides, todo = {0: 0}, [0]
    while todo:
        v = todo.pop()
        for u in adj[v]:
            if u in sides:
                if sides[u] == sides[v]:
                    return False
            else:
                sides[u] = 1 - sides[v]
                todo.append(u)
    return True


def _matches(adj, prism):
    """对照只含 6–28 个点。由独立邻接公式递归检验去编号后的同构。"""
    k = len(adj) // 2
    if prism:
        expected = [{(i//k)*k + (i+j) % k for j in (-1, 1)} | {(i+k) % (2*k)}
                    for i in range(2*k)]
    else:
        expected = [{(i+j) % (2*k) for j in (-1, 1, k)} for i in range(2*k)]
    # 两种模板均顶点传递，固定第一点的像。
    mapping = {0: 0}
    used = {0}

    def extend():
        if len(mapping) == len(adj):
            return True
        v = max(set(range(2*k)) - mapping.keys(),
                key=lambda i: len(expected[i] & mapping.keys()))
        required = {mapping[j] for j in expected[v] if j in mapping}
        for candidate in adj[min(required)] - used:
            if adj[candidate] & used == required:
                mapping[v] = candidate
                used.add(candidate)
                if extend():
                    return True
                used.remove(candidate)
                del mapping[v]
        return False
    return extend()


def check_limit(pos, neg):
    graphs = list(map(adjacency, (pos, neg)))
    n = len(graphs[0])
    require(6 <= n <= 28 and not n % 2 and n == len(graphs[1]), "regular size")
    for i, (graph, doc) in enumerate(zip(graphs, (pos, neg))):
        require(set(doc["x"]) == {0} and all(len(v) == 3 for v in graph), "regularity")
        require(_bipartite(graph) == (i == 0), "bipartite label")
        require(_matches(graph, prism=(n // 2) % 2 == i), "regular family")
    # 同阶、同色、同度保证第一轮即稳定。
    require(first_wl(graphs, [pos["x"], neg["x"]], 1) is None, "regular WL")
    return n // 2


def hand_example():
    results = []
    for a, b in [(0, 1), (1, 0)]:
        edges = [(0, 1), (0, 2), (a, 3), (b, 4), (1, 5), (2, 6), (3, 7)]
        doc = {"x": [0]*8, "edges": [list(e) for e in sorted(edges)]}
        adj = adjacency(doc)
        values = [1]*8
        for _ in range(2):
            values = [values[i] + sum(values[u] for u in ns)
                      for i, ns in enumerate(adj)]
        results.append((values[:2], sum(values), sum(max(0, n-13) for n in values)))
    require(results == [([14, 12], 66, 1), ([13, 13], 66, 0)], "hand calculation")
    return results
