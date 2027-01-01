"""05g 全量验收并隔离留出，另用独立例图验证参赛网络能表达判别规则。"""
from importlib.metadata import version
from itertools import product
import random
import sys

import numpy as np
import torch
from torch import nn

from joint_witness import copy_channel, ramp
from jointcount.spec import seal
from synrace.common import check, digest, encode, record
from synrace.neural import Bank, Net, conf, predict
from .spec import BAGS, HELD, SMALL, SPLITS, checked_root, lock, seed, source
from .trees import HIGH, LOW, audit, draw, graph


@torch.no_grad()
def witness(alg):
    # GIN-0 用 1+度数生成两个目标分叉点指示量和中心指示量。
    check(alg in ("gin0", "gineps"), "witness algorithm")
    net = Net(alg, 0, 0.).eval()
    for p in net.parameters():
        p.zero_()
    for m in net.modules():
        if isinstance(m, nn.BatchNorm1d):
            m.weight.fill_(1.)
            m.running_mean.zero_()
            m.running_var.fill_(1.-m.eps)
    net.lift.weight[0, 0] = 1.
    first = net.layers[0].update
    for j, (low, high) in enumerate(((7, 9), (12, 14), (4, 4))):
        ramp(first[0], 4*j, {0: 1.}, 1.-low)
        ramp(first[0], 4*j+2, {0: 1.}, -high)
        first[3].weight[j, 4*j:4*j+4] = torch.tensor([1., -1., -1., 1.])
    for step in (1, 2):
        unit = net.layers[step].update
        for j in range(2):
            copy_channel(unit[0], unit[3], j)
    last = net.layers[3].update
    for j in range(2):
        ramp(last[0], 2*j, {j: 1.}, 0.)
        last[3].weight[0, 2*j:2*j+2] = torch.tensor([1., -1.])
    last[3].bias[0] = -1.
    net.head[0].weight[0, 48+2] = -100.
    net.head[0].weight[0, 48*4] = 200.
    net.head[0].bias[0] = 1.
    net.head[2].bias[0] = .5
    net.head[2].weight[1, 0] = 1.
    return net


def demonstrate():
    rng = random.Random(570000)
    cases, goal = [], []
    for h, r, g in product((14, 16, 18, 22, 24, 26), LOW, HIGH):
        rows = [(7, 12)]*(h//2-1)+[(3, 12)]*(h//2)+[(r, g)]
        cases.append(graph(rng, rows))
        goal.append(int(r >= 5 and g >= 10))
    data = Bank(cases, None, "cpu").fixed()
    out = {}
    for name in ("gin0", "gineps"):
        logits = predict(witness(name), data).numpy()
        check(np.array_equal(logits.argmax(1), goal), "constructive solution failed")
        out[name] = dict(exact=len(cases), max_error=float(np.abs(logits[:, 1]-goal).max()))
    return out


def build(root):
    rng = random.Random(570101)
    seen, items, checks = set(), {}, {}
    for split, size in SPLITS.items():
        rows, err, redraws, sizes = [], 0., 0, []
        evidence = dict(rounding_splits=0, worst_change=0., max_q=0)
        for m, first in product((1, 2), (0, 1)):
            for _ in range(size//4):
                for _ in range(1000):
                    p, n = draw(rng, split, m, first)
                    if p not in seen and n not in seen:
                        break
                    redraws += 1
                else:
                    raise ValueError("templates exhausted")
                u, v = graph(rng, p), graph(rng, n)
                left, right, error = audit(u, v, split, m, evidence)
                check((left, right) == (p, n), "wrong inverse")
                seen.update((p, n))
                err = max(err, error)
                rows.append((u, v))
                sizes.append(len(u["x"]))
        items[split] = rows
        checks[split] = dict(pairs=size, per_stratum=size//4,
                             vertices=[min(sizes), max(sizes)], max_abs_marginal_error=err,
                             duplicates_redrawn=redraws, first_wl=4, first_degree_joint=3,
                             identical_old_histograms=size, identical_rounded_features=size,
                             identical_color_joint=size, integer=evidence)
        print("audited", split, len(rows), "pairs", flush=True)
    check(len(seen) == 2*sum(SPLITS.values()), "repeated graphs")
    files = {}
    for split, small in (("train", 64), ("valid", 16)):
        part = items[split]
        block = len(part)//4
        order = [rng.sample(range(i*block, i*block+block), block) for i in range(4)]
        used = set()
        for b in BAGS:
            ids = list(range(len(part))) if b == 8 else [
                j for group in order for j in group[b*(small//4):(b+1)*(small//4)]]
            if b != 8:
                check(len(ids) == small and used.isdisjoint(ids), "overlap")
                used.update(ids)
            rows = [(part[i][side], 1-side) for i in ids for side in (0, 1)]
            random.Random(4000000+2*seed(b, "s0")+int(split == "valid")).shuffle(rows)
            name = f"{b}-{split}"
            x, y = zip(*rows, strict=True)
            files[name] = record(root/"bags"/(name+".json"), [x, y])
        check(len(used) == len(SMALL)*small, "subset count")
    for split in HELD:
        keys = rng.sample(range(512), 512)
        back = [None]*512
        for j, k in enumerate(keys):
            back[k] = j
        views = [items[split][k//2][k % 2] for k in keys]
        check(sorted(back) == list(range(512)), "permutation")
        for suffix, value in (("graphs", views), ("key", back)):
            name = f"{split}-{suffix}"
            files[name] = record(root/"blind"/(name+".json"), value, 0)
    return dict(seed=570101, distinct=len(seen), files=files, checks=checks,
                signature=digest(encode(sorted(seen))))


def main():
    check(sys.argv[1:] == ["prepare"], "explicit prepare")
    root, head = checked_root(create=True)
    conf("cpu")
    torch.manual_seed(570101)
    for name in ("bags", "blind"):
        (root/name).mkdir(mode=0o700)
    example = demonstrate()
    data = build(root)
    env = {k: version(k) for k in ("numpy", "scipy", "scikit-learn", "lightgbm", "torch")}
    lock(root)
    seal(root, "prepared", dict(commit=head, source=source(), versions=env,
                                witness=example, task=data))
    print("prepared", data["distinct"], example)


if __name__ == "__main__":
    main()
