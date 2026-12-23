"""03e 的电位核验、逐层读数与两种执行顺序的理论操作量。"""
from collections import defaultdict
from copy import copy

import torch

from gnn2snn.convert.attribution import metrics
from gnn2snn.convert.diagnosis import trace
from gnn2snn.convert.receiver_timing import ARMS, SITES, clock, simulate, target
from gnn2snn.neurons import IntegrateAndFire


def layer_totals(entry, theta, teacher, degrees, original):
    xs, spikes, v = entry["currents"], entry["events"], entry["voltage"]
    if original:
        old = IntegrateAndFire(theta)
        for x, event in zip(xs, spikes, strict=True):
            if not torch.equal(old.step(x), event):
                raise ValueError("原 IF 与 A 发放不符")
        if not torch.equal(old.voltage, v):
            raise ValueError("原 IF 与 A 电位不符")
    q, total = target(xs, theta)
    n, stats = torch.zeros_like(q), {"positions": q.numel()}
    for t, s in enumerate(spikes, 1):
        n = n + s
        stats[f"prefix{t}_sse16"] = int((4*n-t*q).square().sum())
    scale = theta.double()
    actual = v.double()
    expected = scale/2 + total - scale*n
    tol = 64*torch.finfo(v.dtype).eps*(sum(x.double().abs() for x in xs) + 8*scale)
    residual = (expected-actual).abs()
    over, under = n > q, n < q
    near0, near1 = actual.abs() <= tol, (actual-scale).abs() <= tol
    early = ((actual < 0) & (n > 0)) != over
    late = ((actual >= scale) & (n < 4)) != under
    if (not torch.isfinite(actual).all() or (residual > tol).any()
            or (early & ~near0).any() or (late & ~near1).any()):
        raise ValueError("末电位守恒或边界检查失败")
    y = teacher.double()
    delta = n * (scale / 4) - y
    power = delta.square()
    stats.update(final_sse=int((n-q).square().sum()), events=int(n.sum()),
                 outgoing=int((n * degrees[:, None]).sum()),
                 over=int(over.sum()), under=int(under.sum()),
                 near_zero=int(near0.sum()), near_theta=int(near1.sum()),
                 boundary=int((near0 | near1).sum()),
                 over_disagree=int(early.sum()), under_disagree=int(late.sum()),
                 max_abs=float(residual.max()), max_scaled=float((residual/tol).max()),
                 target_energy=float(y.square().sum()), target_sum=float(y.sum()),
                 error_energy=float(power.sum()), bias_sum=float(delta.sum()),
                 over_energy=float((power*over).sum()), under_energy=float((power*under).sum()))
    return stats


def ratios(r):
    p = r["positions"]
    if r["target_energy"] <= 0 or r["target_sum"] <= 0:
        raise ValueError("真实教师的整层激活为零，无法计算相对指标")
    return dict(prefix_mse=[r[f"prefix{i}_sse16"] / (16 * p) for i in range(1, 5)],
                final_mse=r["final_sse"]/p, over_rate=r["over"]/p, under_rate=r["under"]/p,
                error=r["error_energy"]/r["target_energy"], bias=r["bias_sum"]/r["target_sum"],
                over_relative=r["over_energy"]/r["target_energy"],
                under_relative=r["under_energy"]/r["target_energy"])


def operations(layers, shape):
    n, b, e, f, h, c = (shape[k] for k in ("nodes", "graphs", "edges", "features", "width", "classes"))
    ps = [layers[k]["events"] for k in SITES[::2]]
    ss = [layers[k]["events"] for k in SITES[1::2]]
    ds = [layers[k]["outgoing"] for k in SITES[1::2]]
    common = h*sum(ps) + c*sum((4-j)*s for j, s in enumerate(ss))
    projected = h*sum((3-j)*s for j, s in enumerate(ss))
    edges = h*sum((3-j)*d for j, d in enumerate(ds))
    fixed_mac = n*f*h + 4*n*h*h + 4*n*h + 5*b*h*c
    fixed_add = 4*e*h + n*h
    return dict(fixed_mac=fixed_mac, fixed_add=fixed_add, common_add=common,
                transform_first=dict(add=fixed_add+common+projected+12*e*h, mac=fixed_mac+12*n*h),
                expanded=dict(add=fixed_add+common+projected+edges, mac=fixed_mac),
                integrate=32*n*h, compare=32*n*h, reset=sum(ps)+sum(ss))


def counts(ref, labels, z):
    y, top = ref.argmax(1), z.argmax(1)
    hit = (top == labels).to(torch.int8)
    return dict(**metrics(ref, labels, z), correct=int(hit.sum()), teacher=int((y == labels).sum()),
                matches=int((y == top).sum())), hit


@torch.no_grad()
def evaluate(model, batches, theta, plans, old_offset=None):
    """按图序保留三项配对差，不落盘标签或预测。"""
    dev = theta[SITES[0]].device
    start = clock(dev)
    summary = {a: {k: defaultdict(int) for k in SITES} for a in ARMS}
    logits, times, shapes = defaultdict(list), defaultdict(float), []
    for _, batch in batches:
        labels = batch.y
        if labels.shape != (batch.num_graphs,):
            raise ValueError("标签形状错误")
        b = copy(batch)
        del b["y"]
        ref, targets = trace(model, b)
        logits["ref"].append(ref)
        logits["labels"].append(labels)
        degrees = torch.bincount(b.edge_index[0], minlength=b.num_nodes)
        shapes.append((b.num_nodes, b.num_graphs, b.edge_index.size(1)))
        for a in ARMS:
            t = clock(dev)
            z, entries = simulate(model, b, theta, a, plans[a]["codes"], capture=True)
            logits[a].append(z + plans[a]["offset"])
            times[a] += clock(dev)-t
            if a == "A" and old_offset is not None:
                logits["old_offset"].append(z + old_offset)
            for k, entry in entries.items():
                totals = layer_totals(entry, theta[k], targets[k], degrees, a == "A")
                dest = summary[a][k]
                for name, val in totals.items():
                    dest[name] = max(dest[name], val) if name.startswith("max_") else dest[name]+val
            del entry, entries, z
    n, size, e = map(sum, zip(*shapes, strict=True))
    shape = dict(nodes=n, graphs=size, edges=e, features=b.x.shape[1],
                 width=model.cfg.width, classes=model.cfg.classes)
    y, ref = torch.cat(logits["labels"]), torch.cat(logits["ref"])
    results, hits = {}, {}
    for arm, layers in summary.items():
        score, hits[arm] = counts(ref, y, torch.cat(logits[arm]))
        results[arm] = dict(score=score, layers={k: dict(**v, **ratios(v)) for k, v in layers.items()},
                            ops=operations(layers, shape), forward_seconds=times[arm])
    diff = torch.stack([hits["J"] - hits[a] for a in "AMR"], 1).cpu()
    old_score = None if old_offset is None else counts(ref, y, torch.cat(logits["old_offset"]))[0]
    return dict(shape=shape, arms=results, seconds=clock(dev)-start, legacy_offset=old_score), diff
