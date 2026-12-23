"""任务 03b 的独立双精度 GIN 核验。直接读参数，不调用正式拟合与仿真。"""

import torch

from attribution_reference import affine, gin_explicit, norm
from check_gin import make


def search(steps, target, bins):
    peak = target.amax(0)
    scales = [2 ** (-r/4) for r in range(4)]

    def optimal(x, ref):
        error = torch.full_like(peak, float("inf"))
        best = torch.zeros_like(peak)
        ids = torch.zeros_like(peak, dtype=torch.long)
        for k in range(33):
            level = (peak * (scales[k % 4] / (1 << (k//4)))).clamp_min(.001)
            v = level/2
            n = 0
            for current in x:
                v = v + current
                s = v >= level
                n = n + s.long()
                v = torch.where(s, v-level, v)
            new = (n * level / 4 - ref).square().sum(0)
            change = new < error
            best[change] = level[change]
            ids[change] = k
            error = torch.minimum(new, error)
        return best, ids

    if bins is None:
        return optimal(steps, target)
    rows = []
    for j in range(4):
        take = bins == j
        if not take.any():
            take = torch.ones_like(take)
        rows.append(optimal([x[take] for x in steps], target[take]))
    return tuple(torch.stack(items) for items in zip(*rows, strict=True))


def independent_table(w, batch, acts, bins, *, selector=None):
    # 独立的逐步前缀重放。已选层在每个前缀内从半阈值重新开始。
    src, dst = batch.edge_index
    h0 = affine(w, "embed", batch.x.double())
    theta, chosen = {}, {}

    def prefix(end, state):
        h = h0
        for block in range(4):
            skip = h
            p = f"blocks.{block}."
            total = torch.zeros_like(h).index_add_(0, dst, h[src])
            h = (1+w[p+"eps"]) * h + total
            for k in (0, 3):
                key = p + "mlp."
                h = norm(w, key+str(k+1), affine(w, key+str(k), h))
                site = key+str(k+2)
                if site == end:
                    return h
                level = theta[site] if bins is None else theta[site][bins]
                v = state.get(site, level/2) + h
                h = torch.where(v >= level, level, 0.)
                state[site] = v-h
            h = h + skip
        raise ValueError(end)

    for site in acts:
        membrane = {}
        currents = [prefix(site, membrane) for _ in range(4)]
        if selector is None:
            theta[site], chosen[site] = search(currents, acts[site], bins)
        else:
            theta[site], chosen[site] = selector(site, currents, acts[site], bins)
    return theta, chosen


@torch.no_grad()
def independent_check(w, train, cal_ids, debug):
    cal, labels = make(train, cal_ids, 0)
    ref, acts = gin_explicit(w, cal)
    table, chosen, shifts = {}, {}, {}
    names = ("channel", "degree", "random")
    for g, bins in zip(names, labels, strict=True):
        table[g], chosen[g] = independent_table(w, cal, acts, bins)
        z, _ = gin_explicit(w, cal, "A", table[g], bins)
        shifts[g] = (ref - z).mean(0)
    sums = dict.fromkeys(names, 0.)
    energy = 0.
    for chunk in debug.split(128):
        batch, labels = make(train, chunk, 0)
        y, _ = gin_explicit(w, batch)
        energy += y.square().sum().item()
        for g, bins in zip(names, labels, strict=True):
            z, _ = gin_explicit(w, batch, "A", table[g], bins)
            sums[g] += (y - z - shifts[g]).square().sum().item()
    return table, chosen, {g: s/energy for g, s in sums.items()}
