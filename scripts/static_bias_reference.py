"""03d 的独立 CPU 双精度复算。只读参数和 θ，不调用正式网络、校正或发放实现。"""

import torch

from attribution_reference import affine, gin_explicit, norm
from check_gin import make
from pool_threshold_reference import mlp


def reference(w, batch, kind, key, bases, labels, fixed=None):
    """分块推进时间序列。直接对浮点发放值求平均，并在读出输入处显式补静态量。"""
    names = {"C": "channel", "D": "degree", "R": "random"}
    bins = dict(zip("CDR", labels, strict=True))
    source = "old" if key == "old_CC" else "pool" if key == "pool_CC" else "node"
    pair = key if source == "node" else "CC"
    read_only = pair.endswith("_out")
    table = bases[source].tables[names[pair[0]]]
    beta = {} if fixed is None else fixed
    if fixed is None:
        _, acts = (gin_explicit(w, batch) if kind == "gin" else mlp(w, batch))

    def layer(site, sequence):
        t = table[site].double()
        if t.ndim == 2:
            t = t.index_select(0, bins[pair[0]])
        state, pulses = t / 2, []
        for current in sequence:
            charge = current + state
            signal = torch.where(charge < t, 0., t)
            state = charge - signal
            pulses.append(signal)
        if read_only and not site.endswith(".mlp.5"):
            return pulses
        groups = None if read_only or site.startswith("head.") else bins[pair[1]]
        if fixed is None:
            diff = acts[site] - torch.stack(pulses).mean(0)
            if groups is None:
                beta[site] = diff.mean(0)
            else:
                rows = [diff[groups == j] for j in range(4)]
                beta[site] = torch.stack([(r if len(r) else diff).mean(0) for r in rows])
        if read_only:
            return pulses
        delta = beta[site]
        if groups is not None:
            delta = delta.index_select(0, groups)
        return [p + delta for p in pulses]

    def pool(x):
        return x.new_zeros(batch.num_graphs, x.size(1)).index_add_(0, batch.batch, x)

    if kind == "mlp":
        xs = [batch.x.double()] * 4
        for name, n in (("embed", 4), ("head", 2)):
            if name == "head":
                xs = [pool(x) / torch.bincount(batch.batch)[:, None] for x in xs]
            for i in range(n):
                inputs = [affine(w, f"{name}.{2*i}", x) for x in xs]
                xs = layer(f"{name}.{2*i+1}", inputs)
        result = [affine(w, "head.4", x) for x in xs]
    else:
        src, dst = batch.edge_index
        xs = [affine(w, "embed", batch.x.double())] * 4
        result = [affine(w, "heads.0", pool(x)) for x in xs]
        extra = 0
        for j in range(4):
            prefix = f"blocks.{j}."
            h = [x*(1+w[prefix+"eps"]) + torch.zeros_like(x).index_add_(0, dst, x[src]) for x in xs]
            for i in (0, 3):
                name = prefix + "mlp."
                h = [norm(w, name+str(i+1), affine(w, name+str(i), v)) for v in h]
                h = layer(name+str(i+2), h)
            xs = [x+v for x, v in zip(xs, h, strict=True)]
            if read_only:
                extra = extra + beta[prefix+"mlp.5"]
            for t, x in enumerate(xs):
                result[t] += affine(w, f"heads.{j+1}", pool(x + extra))
    return torch.stack(result).mean(0), beta


@torch.no_grad()
def check(w, kind, train, ids, selected, bases):
    keys = ["CC", "DC", "RC", "CD", "CR", "DD", "RR", "old_CC", "pool_CC"]
    if kind == "gin":
        keys.extend(["C_out", "D_out", "R_out"])

    def teacher(b):
        return (gin_explicit(w, b) if kind == "gin" else mlp(w, b))[0]

    b, labels = make(train, ids, 0)
    ann = teacher(b)
    estimates = {}
    for key in keys:
        z, beta = reference(w, b, kind, key, bases, labels)
        estimates[key] = dict(beta=beta, offset=(ann-z).mean(0), numerator=0.)
    denom = 0.
    for part in selected.split(128):
        b, labels = make(train, part, 0)
        ann = teacher(b)
        denom += ann.square().sum().item()
        for key, entry in estimates.items():
            z, _ = reference(w, b, kind, key, bases, labels, entry["beta"])
            entry["numerator"] += (ann - z - entry["offset"]).square().sum().item()
    for item in estimates.values():
        item["error"] = item.pop("numerator") / denom
    return estimates
