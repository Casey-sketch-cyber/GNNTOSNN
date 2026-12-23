"""独立 CPU 双精度复算。直接读参数做函数运算，不使用教师模块前向或 IF 类。"""

import torch
from torch.nn.functional import batch_norm, linear

from check_gin import make


def affine(w, name, x):
    return linear(x, w[name+".weight"], w[name+".bias"])


def norm(w, key, x):
    return batch_norm(x, w[key+".running_mean"], w[key+".running_var"],
                      w[key+".weight"], w[key+".bias"])


def gin_explicit(w, b, mode="ANN", table=None, group=None):
    """逐块算完时间序列再传给下一块，与正式代码的按步重放相互核对。"""
    src, dst = b.edge_index
    ticks = 1 if mode in ("ANN", "Q") else 4
    sequence = [affine(w, "embed", b.x.double())] * ticks
    activations = {}

    def head(x, j):
        pooled = x.new_zeros(b.num_graphs, x.size(1)).index_add_(0, b.batch, x)
        return affine(w, f"heads.{j}", pooled)

    predictions = [head(x, 0) for x in sequence]
    cuts = {"B": {2, 3}, "C": {1, 2, 3}}.get(mode, set())
    for j in range(4):
        if j in cuts:
            sequence = [torch.stack(sequence).mean(0)] * ticks
        prefix = f"blocks.{j}."
        nxt, membrane = [], {}
        for t, x in enumerate(sequence):
            neighbor = torch.zeros_like(x).index_add_(0, dst, x[src])
            h = x * (1 + w[prefix + "eps"]) + neighbor
            for i in (0, 3):
                key = prefix + "mlp."
                h = norm(w, key+str(i+1), affine(w, key+str(i), h))
                site = key + str(i+2)
                if mode == "ANN" or (mode == "L" and j < 3):
                    h = h.relu()
                else:
                    v = table[site] if group is None else table[site][group]
                    if mode == "Q":
                        h = torch.floor(4*h/v + .5).clamp(0, 4) * (v/4)
                    else:
                        charge = membrane.get(site, v/2) + h
                        h = torch.where(charge < v, 0., v)
                        membrane[site] = charge - h
                activations[site] = activations.get(site, 0) + h/ticks
            nxt.append(x+h)
            predictions[t] += head(nxt[-1], j+1)
        sequence = nxt
    return torch.stack(predictions).mean(0), activations


def gin_check(w, train, ids, debug):
    cal, labels = make(train, ids, 0)
    y, acts = gin_explicit(w, cal)
    modes = ("A", "B", "C", "Q", "L")
    groups = ("channel", "degree", "random")

    def tables(q, group):
        def level(x):
            return torch.quantile(x, q, dim=0).clamp_min(.001)
        return {k: level(x) if group is None else torch.stack(
            [level(x[group == j]) for j in range(4)]) for k, x in acts.items()}

    def objective(q):
        err = y - gin_explicit(w, cal, "A", tables(q, None))[0]
        return (err - err.mean(0)).square().sum().item()

    q = min([1., .999, .995, .99, .98, .95, .9], key=objective)
    lookup = {name: tables(q, lab) for name, lab in zip(groups, labels)}
    offsets = {(m, name): (y - gin_explicit(w, cal, m, lookup[name], lab)[0]).mean(0)
               for name, lab in zip(groups, labels) for m in modes}
    site = "blocks.3.mlp.5"
    numerators, layers = {}, {}
    denom = layer_denom = 0.
    for chunk in debug.split(128):
        batch, labels = make(train, chunk, 0)
        ref, targets = gin_explicit(w, batch)
        denom += ref.square().sum().item()
        layer_denom += targets[site].square().sum().item()
        for name, label in zip(groups, labels):
            for mode in modes:
                z, values = gin_explicit(w, batch, mode, lookup[name], label)
                diff = ref - z - offsets[mode, name]
                key = f"{mode}.{name}"
                numerators[key] = numerators.get(key, 0) + diff.square().sum().item()
                if mode in ("A", "L"):
                    local = values[site] - targets[site]
                    layers[key] = layers.get(key, 0) + local.square().sum().item()
    return q, {**{k: n/denom for k, n in numerators.items()},
               **{k+".last": n/layer_denom for k, n in layers.items()}}


def plus_explicit(w, batch, steps):
    """D15 仅邻居通路先经过 gate；自项、两条残差和池化后的 ReLU 单列。"""
    src, dst = batch.edge_index
    x0 = affine(w, "embed", batch.x.double())
    graph_sizes = torch.bincount(batch.batch)[:, None]
    levels, charges = {}, {}

    def activation(name, current, simulate):
        if not simulate:
            positive = current.relu()
            maximum = positive.amax(0)
            levels[name] = torch.where(maximum > 0, maximum, .001)
            return positive
        v = levels[name]
        value = charges.get(name, v/2) + current
        output = torch.where(value >= v, v, 0.)
        charges[name] = value - output
        return output

    def forward(simulate):
        x = x0
        for j in range(5):
            k = f"blocks.{j}."
            msg = activation(k+"conv.gate", x, simulate)
            aggregate = torch.zeros_like(x).index_add_(0, dst, msg.index_select(0, src))
            key = k+"conv.conv."
            a = aggregate + (1 + w[key+"eps"]) * x
            a = affine(w, key+"nn.0", a)
            a = activation(key+"nn.1", a, simulate)
            a = affine(w, key+"nn.2", a)
            h = norm(w, k+"norm1", x + activation(k+"act.0", a, simulate))
            ff = activation(k+"ff.1", affine(w, k+"ff.0", h), simulate)
            x = norm(w, k+"norm2", h + affine(w, k+"ff.3", ff))
        mean = x.new_zeros(batch.num_graphs, x.size(1)).index_add_(0, batch.batch, x) / graph_sizes
        last = activation("head.1", affine(w, "head.0", mean), simulate)
        return affine(w, "head.2", last)

    ref = forward(False)
    total = torch.zeros_like(ref)
    for _ in range(steps):
        total.add_(forward(True))
    return ref, total/steps
