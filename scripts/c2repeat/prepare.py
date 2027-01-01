"""只从封存的生成规则还原旧模板摘要，不读取以前的盲测文件。"""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import random
import sys

from jointcount.audit import pair
from jointcount.generate import centers, graph
from jointcount.spec import SPLITS, STRATA
from .design import (BATCHES, SIGNATURE, SIZES, base_seed, check, digest, encode,
                     environment, locate, locked, record, seal, sources)


def legacy_signatures():
    rng = random.Random(560103)
    seen = set()
    for split, size in SPLITS.items():
        for stratum in STRATA:
            for _ in range(size//4):
                for _ in range(1000):
                    p, n = centers(rng, "C2", split, stratum)
                    if p not in seen and n not in seen:
                        break
                else:
                    raise ValueError("duplicate")
                for template in (p, n):
                    seen.add(template)
                    # C2 中每中心有两处分叉，旧图生成器只用了一次数组乱序。
                    rng.shuffle(list(range(1+sum(3+2*c for c, _, _ in template))))
    check(len(seen) == 4096 and digest(encode(sorted(seen))) == SIGNATURE, "legacy template hash")
    return {digest(encode(p)) for p in seen}


def draw(b, sizes=SIZES, *, testing=False):
    start = base_seed(b)
    check(testing or sizes == SIZES, "full registered splits")
    rng = random.Random((980101 if testing else 580101)+b)
    data, info, keys = {}, {}, set()
    for split, n in sizes.items():
        check(n > 0 and n % 4 == 0, "strata")
        batch, high, hist = [], 0., Counter()
        for st in STRATA:
            for _ in range(n//4):
                p, q = centers(rng, "C2", split, st)
                first, second = graph(rng, "C2", p), graph(rng, "C2", q)
                l, r, gap = pair("C2", split, first, second, st[0])
                check((p, q) == (l, r), "independent template")
                high = max(high, gap)
                hist[len(p)] += 1
                keys.update((digest(encode(p)), digest(encode(q))))
                batch.extend([first, second])
        info[split] = dict(pairs=n, per_stratum=n//4, centers=dict(hist),
                           max_abs_marginal_error=high, first_wl=2, first_joint=2)
        if split == "same":
            order = list(range(2*n))
            random.Random(4000000+start).shuffle(order)
            inverse = [0]*len(order)
            for i, j in enumerate(order):
                inverse[j] = i
            check([order[i] for i in inverse] == list(range(2*n)), "inverse permutation")
            data["graphs"], data["key"] = [batch[j] for j in order], inverse
        else:
            rows = [(v, 1-(i%2)) for i, v in enumerate(batch)]
            random.Random(3000000+2*start+int(split == "valid")).shuffle(rows)
            data[split] = list(zip(*rows, strict=True))
    check(len(keys) == 2*sum(sizes.values()), "within-batch template duplicate")
    return data, keys, info


def generate(task):
    root, b = task
    data, keys, info = draw(b)
    files = {}
    for name, payload in data.items():
        blind = name in ("graphs", "key")
        path = root/("blind" if blind else "bags")/f"{b}-{name}.json"
        files[name] = record(path, payload, 0 if blind else 0o400)
    return str(b), keys, dict(batch=b, generation=580101+b, seed=base_seed(b), checks=info,
                              template_hash=digest(encode(sorted(keys))), files=files)


def prepare():
    root, head = locate(True)
    for folder in ("bags", "blind"):
        (root/folder).mkdir(mode=0o700)
    seen, meta = legacy_signatures(), {}
    with ProcessPoolExecutor(max_workers=16) as pool:
        for b, keys, detail in pool.map(generate, [(root, b) for b in BATCHES]):
            check(seen.isdisjoint(keys), "cross-batch template collision")
            seen.update(keys)
            meta[b] = detail
            if len(meta) % 8 == 0:
                print("batches", len(meta), flush=True)
    check(len(seen) == 4096+43008, "template total")
    locked(root)
    seal(root, "prepared", dict(commit=head, source=sources(), versions=environment(),
         batches=meta, unique_new=43008, previous=SIGNATURE, overlap=0,
         template_hash=digest(encode(sorted(seen)))))
    print("checked 64 independent sets")


if __name__ == "__main__":
    check(sys.argv[1:] == ["prepare"], "explicit preparation")
    prepare()
