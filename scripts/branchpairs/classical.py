"""为纯结构补题保留原核并增加通用度数联合核。"""
from __future__ import annotations

import pickle

import numpy as np
from scipy import sparse

from jointcount.classical import infer, select_joint
from jointcount.features import DIM, joint
from jointcount.freeze import classic_summary
from synrace.classic import fit_svm, fit_tree
from synrace.common import CS, check, read, write
from .trees import degree_features, single


def structural(graphs):
    # 零填充只为复用相同的截取、内积及归一化实现。
    return sparse.vstack([sparse.csr_matrix(np.pad(degree_features(g),
                          ((0, 0), (0, DIM-256))).astype(float).reshape(1, -1))
                          for g in graphs], format="csr")


def pair_fit(tr, va, y, v, seed):
    combined, index, chosen, ans = [], None, None, None
    for kind, func in (("color", joint), ("degree", structural)):
        state, row, output = select_joint(func(tr), func(va), y, v, seed)
        if kind == "color":
            check(all(z["valid"] == len(v)//2 for z in row["grid"]), "color proxy")
        current = len(combined)+row["chosen"]
        combined.extend([dict(r, feature=kind) for r in row["grid"]])
        if index is None or row["valid"] > combined[index]["valid"]:
            index, chosen, ans = current, (dict(state, feature=kind), row), output
    state, row = chosen
    return state, dict(row, chosen=index, grid=combined), ans


def apply(alg, state, graphs, cache):
    if alg == "wl":
        return infer(alg, state, graphs)
    feature = state["feature"] if alg == "joint" else "single"
    if feature not in cache:
        cache[feature] = {"single": single, "degree": structural, "color": joint}[feature](graphs)
    return infer(alg, state, graphs, cache[feature])


def train(alg, tv, seed, path):
    (tr, train_y), (va, valid_y) = tv
    y, v = np.array(train_y), np.array(valid_y)
    if alg == "joint":
        state, row, expected = pair_fit(tr, va, y, v, seed)
    else:
        a, b = (None, None) if alg == "wl" else (single(tr), single(va))
        state, row, expected = (fit_tree(a, b, y, v, seed) if alg == "tree"
                                else fit_svm(alg, tr, va, y, v, a, b, seed))
    sha = write(path, pickle.dumps(state, protocol=5))
    reloaded = pickle.loads(read(path, sha))
    check(np.array_equal(apply(alg, reloaded, va, {}), expected), "validation prediction mismatch")
    return dict(row, seed=seed, model_sha=sha, v_size=len(v), t_size=len(y), reload_ok=True)


def detail(alg, row, seed, b):
    if alg != "joint":
        return classic_summary(alg, row, seed, b)
    grid = row["grid"]
    check(len(grid) == 84 and row["seed"] == seed and row["reload_ok"]
          and row["v_size"] == (512 if b == 8 else 32) and row["t_size"] == 4*row["v_size"]
          and all(0 <= x["valid"] <= row["v_size"] for x in grid)
          and [x["feature"] for x in grid] == ["color"]*42+["degree"]*42
          and [x["C"] for x in grid] == list(CS)*12, "joint grid")
    ix = max(range(84), key=lambda j: grid[j]["valid"])
    c = grid[ix]["C"]
    boundary = c in (CS[0], CS[-1])
    limited = boundary and grid[ix+(1 if c == CS[0] else -1)]["valid"] < grid[ix]["valid"]
    check(row["chosen"] == ix and row["valid"] == grid[ix]["valid"]
          and row["boundary"] == boundary and row["limited"] == limited, "choice mismatch")
    return row
