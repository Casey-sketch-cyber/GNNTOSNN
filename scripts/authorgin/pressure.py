"""只用人造的 4000+500 个向量，估计强正则和弱正则端点的 SVM 代价。"""
import os
import resource
from time import monotonic

import numpy as np
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_info

from countgin.base import need, record
from .gate import bound, environment, root
from .recipes import CS, KERNELS, RBF, SCALES
from .traditional import fit_entry, standardized


def inputs(samples, rng):
    x = rng.normal(size=(samples, 48))
    x[:, 4:] += x[:, :1]
    xx, vx, n = standardized(x[:4000], x[4000:])
    for g in SCALES:
        yield "svm", g, np.exp((-g/n)*xx), np.exp((-g/n)*vx)
    del xx, vx
    # 共同的常数层、稀疏偏斜的计数特征。不是实图上的 WL 字典。
    hist = rng.multinomial(500, np.full(96, 1/96), size=samples)
    hist = np.column_stack([np.full(samples, 500), hist]).astype(np.float64)
    z = hist / np.linalg.norm(hist, axis=1, keepdims=True)
    yield "wl", 1, z[:4000] @ z[:4000].T, z[4000:] @ z[:4000].T
    yield "oa", 1, 1.-cdist(hist[:4000], hist[:4000], metric="cityblock")/2000., (
        1.-cdist(hist[4000:], hist[:4000], metric="cityblock")/2000.)


def main():
    sha, env = bound(), environment()
    need(os.environ["CUDA_VISIBLE_DEVICES"] == "" and root().parent.name == "rank", "服务器 CPU")
    need(all(p["num_threads"] == 1 for p in threadpool_info()), "非单线程")
    seed = 5401
    rng = np.random.default_rng(seed)
    y = rng.permutation(np.arange(4500, dtype=np.int64) % 5)
    results = []
    start = monotonic()
    for m, g, t, v in inputs(len(y), rng):
        for c in (CS[0], 1., CS[-1]):
            i = RBF.index(("local", c, g)) if m == "svm" else KERNELS.index((g, c))
            state, row, _ = fit_entry(m, i, t, y[:4000], v, y[4000:])
            item = dict(method=m, scale=g, C=c, seconds=row["seconds"],
                        iterations=int(state.n_iter_.sum()), converged=state.fit_status_ == 0)
            print(m, g, c, round(item["seconds"], 2), item["iterations"], flush=True)
            results.append(item)
    need(len(results) == 30, "缺测")
    obj = dict(commit=sha, synthetic=True, seed=seed, environment=env, train=4000, valid=500,
               classes=5, timings=results, seconds=monotonic()-start,
               max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    print(record(root()/"reports"/("cpu-cost-"+sha[:10]+".json"), obj))


if __name__ == "__main__":
    main()
