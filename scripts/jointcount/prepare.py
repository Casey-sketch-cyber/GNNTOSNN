"""先验收所有图，独立打乱单图后才写训练包。留出图和配对表分别停用读权限。"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from importlib.metadata import version
import os
from pathlib import Path
import random
import sys

from synrace.common import check, digest, encode, record
from .audit import pair
from .generate import centers, graph
from .spec import (HELD, SPLITS, STRATA, TASKS, checkin, hashes, input_lock, seal, seed)


def build_task(task, root, sizes=SPLITS, origin=560101):
    init = origin+TASKS.index(task)
    rng = random.Random(init)
    seen, groups, details = set(), {}, {}
    for split, total in sizes.items():
        check(total % 4 == 0, "unbalanced size")
        cases = []
        duplicates, gap = 0, 0.
        order, ncenters = [], []
        for stratum in STRATA:
            for _ in range(total//4):
                for attempt in range(1000):
                    p, n = centers(rng, task, split, stratum)
                    if p not in seen and n not in seen:
                        break
                    duplicates += 1
                else:
                    raise ValueError("exhausted unique templates")
                first, second = graph(rng, task, p), graph(rng, task, n)
                l, r, err = pair(task, split, first, second, stratum[0])
                check((l, r) == (p, n), "independent decoding")
                gap = max(gap, err)
                seen.update((l, r))
                order.append(len(first["x"]))
                ncenters.append(len(l))
                cases.append((first, second))
        groups[split] = cases
        details[split] = dict(pairs=total, per_stratum=total//4,
                              duplicates_redrawn=duplicates, max_abs_marginal_error=gap,
                              vertices=[min(order), max(order)], centers=dict(Counter(ncenters)),
                              first_wl=int(task[-1]), first_joint=int(task[-1]),
                              identical_old_histograms=total, identical_rounded_features=total)
    check(len(seen) == 2*sum(sizes.values()), "template overlap")
    split_hash = digest(encode(sorted(seen)))
    report = dict(seed=init, task=task, distinct=len(seen), signature=split_hash, checks=details)
    if root is None:
        return report
    files = {}
    for split, small in (("train", 64), ("valid", 16)):
        cases = groups[split]
        pool = len(cases)//4
        index = [rng.sample(range(k*pool, (k+1)*pool), pool) for k in range(4)]
        used = set()
        for b in range(9):
            ids = list(range(len(cases))) if b == 8 else [
                k for block in index for k in block[b*(small//4):(b+1)*(small//4)]]
            if b != 8:
                check(len(ids) == small and used.isdisjoint(ids), "small subset overlap")
                used.update(ids)
            rows = [(cases[k][z], 1-z) for k in ids for z in (0, 1)]
            random.Random(3000000+2*seed(task, b)+int(split == "valid")).shuffle(rows)
            graphs, labels = zip(*rows, strict=True)
            name = f"{task}-{b}-{split}"
            files[name] = record(root/"bags"/(name+".json"), [graphs, labels])
        check(len(used) == 8*small, "sample count")
    for split in HELD:
        cases = groups[split]
        ids = rng.sample(range(len(cases)*2), 2*len(cases))
        key = [None]*len(ids)
        for i, j in enumerate(ids):
            key[j] = i
        check(sorted(key) == list(range(len(ids))), "blind inverse")
        views = [cases[j//2][j % 2] for j in ids]
        for label, payload in (("graphs", views), ("key", key)):
            name = f"{task}-{split}-{label}"
            files[name] = record(root/"blind"/(name+".json"), payload, 0)
    print("audited", task, report["distinct"], flush=True)
    return dict(report, files=files)


def main():
    check(sys.argv[1:] == ["prepare"], "explicit action required")
    root, commit = checkin()
    for name in ("bags", "blind"):
        (root/name).mkdir(mode=0o700)
    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(build_task, t, root) for t in TASKS]
        results = [f.result() for f in futures]
    input_lock(root)
    env = {k: version(k) for k in ("torch", "numpy", "scipy", "scikit-learn", "lightgbm")}
    seal(root, "prepared", dict(commit=commit, versions=env, source=hashes(),
                                tasks={r["task"]: r for r in results}))
    print("prepared", sum(r["distinct"] for r in results), flush=True)


if __name__ == "__main__":
    main()
