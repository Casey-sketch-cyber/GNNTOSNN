"""03c 的独立 CPU 复算。网络直接读参数，按时间步重放前缀，分通道用 NumPy 枚举。"""

import numpy as np
import torch

from attribution_reference import affine, gin_explicit
from check_gin import make
from if_threshold_reference import independent_table, search


def enumerate_channel(rows, energy):
    """rows 中每项都是[档位, 图]。每个通道单算，不调用正式内积求解器。"""
    if not energy:
        return [0] * len(rows)
    keys, vectors = [], []
    for values in rows:
        _, unique = np.unique(values, axis=0, return_index=True)
        idx = np.sort(unique)
        keys.append(idx)
        vectors.append(values[idx])
    ndim = len(rows)
    shape = tuple(map(len, vectors))
    loss = np.zeros(shape, dtype=np.float64)
    for j in reversed(range(ndim)):
        x = vectors[j]
        part = np.sum(x**2, axis=-1)
        for i in range(j):
            # 把第 j 组与前面各组的交叉项先累加，最后合并。
            term = 2 * np.einsum("ig,jg->ij", vectors[i], x)
            part = part + term.reshape((-1,) + (1,)*(j-i-1) + (len(x),))
        loss += part.reshape(part.shape + (1,)*(ndim-j-1))
    near = np.where(loss <= loss.min() + 1.e-10 * energy)
    residual = np.zeros((len(near[0]), rows[0].shape[1]))
    for group, ids in zip(vectors, near, strict=True):
        residual += group[ids]
    exact = np.sum(residual**2, axis=1)
    best = exact.min()
    options = np.flatnonzero(exact <= best + 1.e-12 * energy)
    return list(min((tuple(int(k[x[i]]) for k, x in zip(keys, near, strict=True))
                     for i in options), key=lambda ks: (sum(ks), ks)))


def reference_selection(steps, target, bins, batch, average):
    peak = target.max(0).values
    ngraphs, width = batch.num_graphs, target.shape[1]
    factor = [2. ** (-i / 4) for i in range(4)]
    levels = torch.stack([(peak * (factor[k % 4] / 2**(k//4))).clamp_min(.001)
                          for k in range(33)])
    if bins is None:
        count = 1
        labels = batch.batch
    else:
        count = 4
        labels = bins*ngraphs + batch.batch
    total = torch.zeros(count*ngraphs, width, dtype=torch.double).index_add_(0, labels, target)
    err = []
    for value in levels:
        n = torch.zeros_like(target, dtype=torch.long)
        v = value / 2
        for x in steps:
            v = v + x
            spike = v >= value
            n.add_(spike.long())
            v = torch.where(spike, v-value, v)
        pulses = torch.zeros_like(total, dtype=torch.long).index_add_(0, labels, n)
        err.append((pulses * value / 4 - total).view(count, ngraphs, width))
    s = torch.stack(err, dim=1)
    ref = total.view(count, ngraphs, width).sum(0)
    if average:
        sizes = torch.bincount(batch.batch)
        s /= sizes[:, None]
        ref /= sizes[:, None]
    energy = (ref**2).sum(0)
    indices = torch.empty(count, width, dtype=torch.long)
    missing = [j for j in range(count) if bins is not None and not (bins == j).any()]
    values = s.numpy()
    for col in range(width):
        k = enumerate_channel(values[:, :, :, col], float(energy[col]))
        if missing:
            fallback = enumerate_channel([values[:, :, :, col].sum(0)], float(energy[col]))[0]
            for j in missing:
                k[j] = fallback
        indices[:, col] = torch.tensor(k)
    table = torch.stack([levels[ids, torch.arange(width)] for ids in indices])
    return (table, indices) if bins is not None else (table[0], indices[0])


def mlp(w, batch, table=None, bins=None, end=None):
    """不调用模型。end 非空时，只返回该激活收到的四个输入。"""
    state, acts, outputs = {}, {}, []
    for _ in range(4 if table is not None else 1):
        x = batch.x.double()
        for name, layers in (("embed", 4), ("head", 2)):
            if name == "head":
                pooled = x.new_zeros(batch.num_graphs, x.size(1)).index_add_(0, batch.batch, x)
                x = pooled / torch.bincount(batch.batch)[:, None]
            for j in range(layers):
                x = affine(w, f"{name}.{2*j}", x)
                site = f"{name}.{2*j+1}"
                if site == end:
                    break
                if table is None:
                    x = acts[site] = x.relu()
                else:
                    value = table[site]
                    if name == "embed" and bins is not None:
                        value = value[bins]
                    v = state.get(site, value/2) + x
                    x = torch.where(v >= value, value, 0.)
                    state[site] = v - x
            if site == end:
                break
        outputs.append(x if end else affine(w, "head.4", x))
    return outputs if end else (torch.stack(outputs).mean(0), acts)


def independent_mlp(w, batch, acts, bins, selector):
    table, choices = {}, {}
    for site, target in acts.items():
        currents = mlp(w, batch, table, bins, site)
        group = bins if site.startswith("embed.") else None
        table[site], choices[site] = selector(site, currents, target, group)
    return table, choices


@torch.no_grad()
def pooled_check(w, kind, train, cal_ids, debug):
    cal, labels = make(train, cal_ids, 0)
    is_mlp = kind == "mlp"

    def infer(b, lookup=None, group=None):
        if is_mlp:
            return mlp(w, b, lookup, group)
        return gin_explicit(w, b, "ANN" if lookup is None else "A", lookup, group)

    def select(site, xs, activation, bins):
        if site == "embed.7" or site.endswith(".mlp.5"):
            return reference_selection(xs, activation, bins, cal, is_mlp)
        return search(xs, activation, bins)

    ref, acts = infer(cal)
    table, chosen, shift = {}, {}, {}
    names = ("channel", "degree", "random")
    build = independent_mlp if is_mlp else independent_table
    for g, bins in zip(names, labels, strict=True):
        table[g], chosen[g] = build(w, cal, acts, bins, selector=select)
        shift[g] = (ref - infer(cal, table[g], bins)[0]).mean(0)
        print("独立核对表", g, flush=True)
    num = dict.fromkeys(names, 0.)
    denom = 0.
    for chunk in debug.split(128):
        batch, labels = make(train, chunk, 0)
        target, _ = infer(batch)
        denom += target.square().sum().item()
        for g, bins in zip(names, labels, strict=True):
            z, _ = infer(batch, table[g], bins)
            num[g] += (target - z - shift[g]).square().sum().item()
    return table, chosen, {g: num[g]/denom for g in names}
