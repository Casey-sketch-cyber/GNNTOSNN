"""B 的单线程合成训练与重载，含独立的逐图图核计算。"""
from collections import Counter
import os
from pathlib import Path
import tempfile

import numpy as np
from sklearn.metrics.pairwise import rbf_kernel
import torch

from countgin.base import need, record
from countgin.features import kernel_library
from countgin.graphs import library
from . import fitting, inputs, models, partition, recipes, traditional
from .check_ops import artificial
from .gate import bound, environment, official, root


def data(factory, c):
    count = 240
    rng = np.random.default_rng(83+c)
    sizes = rng.integers(6, 24, size=count)
    p = artificial(sizes.tolist())
    p["y"] = (sizes % c).astype(np.int64)
    d, _ = partition.structural({k: p[k] for k in ("n", "m", "adj", "y")}, factory)
    idx = np.arange(count)
    return (partition.slice_graphs(d, idx < 160, True),
            partition.slice_graphs(d, (idx >= 160) & (idx < 200), True),
            partition.slice_graphs(d, idx >= 200, False))


def reference(p, h):
    return [Counter((i, int(x)) for i in range(h+1) for x in p["colors"][i, u:v])
            for u, v in zip(p["ptr"][:-1], p["ptr"][1:], strict=True)]


def pair(a, b, mode):
    def base(x, z):
        if mode == "wl":
            return sum(count*z.get(item, 0) for item, count in x.items())
        return sum((x & z).values())
    return base(a, b)/np.sqrt(base(a, a)*base(b, b))


def kernels(lib, t, v):
    found = set()
    for mode, h, gram, cross in traditional.graph_kernels(lib, t, v, True):
        found.add((mode, h))
        left, right = reference(t, h), reference(v, h)
        for r in [0, 6, 10, len(right)-1]:
            for j in [0, 1, 9, len(left)-1]:
                np.testing.assert_allclose(pair(left[r], left[j], mode), gram[r, j], atol=1e-13)
                np.testing.assert_allclose(pair(right[r], left[j], mode), cross[r, j], atol=1e-13)
    need(len(found) == 8, "核配置不全")
    a, b = inputs.classic_input(t), inputs.classic_input(v)
    for k in a:
        x, y, d = traditional.standardized(a[k], b[k])
        std = a[k].std(0)
        scale = np.where(std > 1e-10, std, 1.)
        mu = a[k].mean(0)
        expected = (a[k]-mu)/scale
        query = (b[k]-mu)/scale
        for gamma in (min(recipes.SCALES), max(recipes.SCALES)):
            np.testing.assert_allclose(np.exp(-gamma/d*x),
                                       rbf_kernel(expected, gamma=gamma/d), atol=1e-10)
            np.testing.assert_allclose(np.exp(-gamma/d*y),
                                       rbf_kernel(query, expected, gamma=gamma/d), atol=1e-10)


def run(cls, c, sha, directory, dll, lib):
    t, v, h = data(dll, c)
    kernels(lib, t, v)
    path = directory/str(c)
    path.mkdir()
    for batch in t, v, h:
        for val in batch.values():
            val.setflags(write=False)
    klass = traditional.fit(lib, t, v, path/"cpu")
    other = traditional.infer(lib, t, h, path/"cpu", {m: klass[m]["selected"] for m in klass})
    for m, preds in other.items():
        need(preds.shape == (len(h["n"]),) and 0 <= preds.min() and preds.max() < c,
             "传统模型预测")
        need(len(klass[m]["rows"]) == len(recipes.TRAD[m]), "筛选范围")
    key = "rb" if c == 2 else "r5"
    dev = torch.device("cpu")
    results = {}
    for name in recipes.NETS:
        out = fitting.fit(cls, sha, key, name, t, v, path/name, dev, path/"STOP", short=2)
        rows = out["rows"]
        results[name] = len(rows)
        need(len(rows) == 11 or name == "gin" and len(rows) == 14, "拟合次数")
        for method, chosen in out["selected"].items():
            winner = min(rows[:4 if method == "original" else 8], key=recipes.selection)
            need(tuple(r["seed"] for r in chosen) == recipes.REPEATS and
                 all(r["cell"] == winner["cell"] for r in chosen), "筛选及复训")
            for row in chosen:
                net, cfg = fitting.reload(cls, path/name/row["file"], row, sha, key, dev)
                batch = (inputs.AuthorBank if cfg.author else inputs.Bank)(h, dev)
                logits = fitting.infer(net, cfg, inputs.fixed_batches(batch))
                need(logits.shape == (len(h["n"]), c), "无标签推断")
    return dict(classes=c, neural=results, traditional={k: len(v["rows"]) for k, v in klass.items()},
                dense_checks=True, reloaded=True)


if __name__ == "__main__":
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and root().parent.name == "rank", "CPU")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sha = bound()
    env = environment()
    cls, _ = official()
    work = Path(tempfile.mkdtemp(dir=root()/"tmp"))
    dll = library(work)
    lib = kernel_library(work)
    checked = [run(cls, c, sha, work, dll, lib) for c in (2, 5)]
    print(record(root()/"reports"/("fit-test-"+sha[:10]+".json"),
                 dict(commit=sha, synthetic=True, environment=env, tested=checked)))
