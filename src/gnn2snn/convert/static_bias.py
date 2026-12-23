"""03d 已锁阈值的静态校正。每次只在一个无标签校准批次上估计偏置。"""

from collections import defaultdict
from contextlib import ExitStack

import torch
from torch import nn
from torch_geometric.nn import global_mean_pool

from gnn2snn.convert.attribution import activation_totals, layer_metrics, metrics
from gnn2snn.convert.diagnosis import bias, resolve, trace
from gnn2snn.convert.measure import accumulate, degree_summary
from gnn2snn.convert.pool_threshold import PoolErrors, sites
from gnn2snn.metrics import output_error
from gnn2snn.neurons import IntegrateAndFire
from gnn2snn.stage1 import degree, groups, limits
from gnn2snn.teachers.layers import incoming_sum

GROUP = {"C": "channel", "D": "degree", "R": "random"}
MAIN = ("CC", "DC", "RC")
FULL = MAIN + ("CD", "CR", "DD", "RR", "old_CC", "pool_CC")
READOUT = ("C_out", "D_out", "R_out")
BASES = ("old", "node", "pool")


def variants(kind):
    if kind not in ("gin", "mlp"):
        raise ValueError("仅核验 GIN 与 MLP")
    return FULL + (READOUT if kind == "gin" else ())


def scheme(key):
    """返回阈值来源、阈值分组、偏置分组。None 表示只对读出校正。"""
    if key in READOUT:
        return "node", GROUP[key[0]], None
    if key not in FULL:
        raise ValueError(key)
    source, _, pair = key.rpartition("_")
    return source or "node", GROUP[pair[0]], GROUP[pair[1]]


def correction(target, theta, counts, label=None):
    """对节点等权。空组回退，运算按实际使用的阈值进行。"""
    if target.ndim != 2 or not target.numel() or counts.shape != target.shape:
        raise ValueError("均值输入不匹配")
    if counts.dtype != torch.uint8 or (counts > 4).any():
        raise ValueError("仅接受四步整数发放次数")
    residual = target.double() - theta.double() * counts / 4
    if not torch.isfinite(residual).all():
        raise ValueError("偏置输入非有限")
    common = residual.mean(0)
    if label is None:
        return common.to(target)
    if label.shape != (len(target),) or ((label < 0) | (label > 3)).any():
        raise ValueError("组号不符")
    rows = []
    for i in range(4):
        part = residual[label == i]
        rows.append(part.mean(0) if len(part) else common)
    return torch.stack(rows).to(target)


def fit_layers(model, b, reference, theta, label):
    """用已校正上游算下一个 ReLU 的四步输入，固定 θ，不改变本处复位。"""
    beta = {}

    def sequential(modules, prefix, xs, bins):
        for i, module in enumerate(modules):
            if not isinstance(module, nn.ReLU):
                xs = [module(x) for x in xs]
                continue
            k = f"{prefix}.{i}"
            cell = IntegrateAndFire(theta[k])
            events = [cell.step(x) for x in xs]
            count = torch.stack(events).sum(0, dtype=torch.uint8)
            delta = beta[k] = correction(reference[k], theta[k], count, bins)
            static = delta if bins is None else delta[bins]
            xs = [spike * theta[k] + static for spike in events]
        return xs

    if model.cfg.model == "gin":
        xs = [model.embed(b.x)] * 4
        for i, block in enumerate(model.blocks):
            currents = [(1 + block.eps)*x + incoming_sum(x, b.edge_index) for x in xs]
            ys = sequential(block.mlp, f"blocks.{i}.mlp", currents, label)
            xs = [x+y for x, y in zip(xs, ys, strict=True)]
    elif model.cfg.model == "mlp":
        xs = sequential(model.embed, "embed", [b.x]*4, label)
        means = [global_mean_pool(x, b.batch, b.num_graphs) for x in xs]
        sequential(model.head, "head", means, None)
    if beta.keys() != theta.keys():
        raise ValueError("逐层校正未覆盖所有神经元")
    return beta


def simulate(model, b, theta, beta):
    """时序重放，β 已展开为每节点的静态量。空字典表示原始无校正路径。"""
    if model.training or (beta and beta.keys() != theta.keys()):
        raise ValueError("需要评估模式与完整的静态表")
    cells, counts = {}, {}

    def replace(k):
        def hook(module, inputs, output):
            spike = cells[k].step(inputs[0])
            if k not in counts:
                counts[k] = spike.to(torch.uint8)
            else:
                counts[k].add_(spike)
            charge = spike * theta[k]
            return charge + beta[k] if beta else charge
        return hook

    with ExitStack() as stack:
        for key, module in model.named_modules():
            if isinstance(module, nn.ReLU):
                cells[key] = IntegrateAndFire(theta[key])
                stack.enter_context(module.register_forward_hook(replace(key)))
        if cells.keys() != theta.keys():
            raise ValueError("阈值表与神经元不符")
        output = sum(model(b) for _ in range(4)) / 4
    return output, counts


def readout_increment(model, b, beta):
    """第 j 块的静态向量同样进入后续残差读出，嵌入自身不变。"""
    if model.cfg.model != "gin" or set(beta) != set(sites("gin")[0]):
        raise ValueError("读出对照仅限四块 GIN 的块末激活")
    shift, cumulative = 0, 0
    for j, head in enumerate(list(model.heads)[1:]):
        cumulative = cumulative + beta[f"blocks.{j}.mlp.5"]
        shift = shift + head.weight @ cumulative
    return b.ptr.diff()[:, None] * shift


def labels_for(batch, base, ids):
    if not base.bounds.numel():
        return dict.fromkeys(GROUP.values())
    return groups(batch, base.bounds, base.c, "train", ids)


def parameters(key, bases, labels):
    source, t, b = scheme(key)
    table = bases[source].tables[t]
    # 旧 A 同一文件还含照搬版的嵌入与残差输出量表。它们不是 IF 位置。
    extras = {"embed", *(f"blocks.{j}" for j in range(4))}
    active = {k: v for k, v in table.items() if k not in extras}
    return resolve(active, labels[t]), labels.get(b)


def execute(model, batch, key, theta, bins, beta):
    """只校正读出时，中间激活读数保留无 β 轨迹。"""
    direct = key in READOUT
    active = {} if direct else resolve(beta, bins)
    out, counts = simulate(model, batch, theta, active)
    if direct:
        out = out + readout_increment(model, batch, beta)
    actual = {k: theta[k] * n / 4 + active.get(k, 0) for k, n in counts.items()}
    return out, actual


def locked_groups(batch, bases, cpu_check=None):
    """仅跨设备独立复算时同时检查数值误差和所有整数入度的分组。"""
    base = bases["node"]
    locked = base.bounds
    if any(p.c != base.c or p.bounds.dtype != locked.dtype
           or not torch.equal(p.bounds, locked) for p in bases.values()):
        raise ValueError("校准种子或锁表组界不一致")
    d = degree(batch)
    current = limits(d)
    if (locked.shape != current.shape or not torch.isfinite(locked).all()
            or not torch.isfinite(current).all()):
        raise ValueError("组界形状或数值异常")
    if cpu_check is None:
        if not torch.equal(locked, current):
            raise ValueError("同设备校准组界与原表不一致")
        return
    if (batch.x.device.type != "cpu" or batch.x.dtype != torch.double or d.device.type != "cpu"
            or locked.device.type != "cpu" or locked.dtype != torch.double or locked.shape != (3,)
            or base.c != 0 or cpu_check != {}):
        raise ValueError("跨设备检查仅限 CPU 双精度独立复算")
    delta = (locked-current).abs().max().item()
    changed = (torch.bucketize(d, locked) != torch.bucketize(d, current)).sum().item()
    if (delta > 1e-10 or not torch.equal(locked.floor(), current.floor())
            or locked.floor().tolist() != [6, 8, 10] or changed != 0):
        raise ValueError("跨设备的入度组界或分组不符")
    cpu_check.update(bounds=locked.tolist(), recomputed=current.tolist(),
                     floors=locked.floor().long().tolist(), max_difference=delta,
                     different_nodes=int(changed), nodes=d.numel())


@torch.no_grad()
def calibrate(model, b, ids, bases, *, cpu_check=None):
    if model.training or "y" in b or set(bases) != set(BASES):
        raise ValueError("要求评估模式、三份锁表和无标签训练图")
    base = bases["node"]
    locked_groups(b, bases, cpu_check)
    labels = labels_for(b, base, ids)
    ref, targets = trace(model, b)
    out, cal = {}, {}
    for key in variants(model.cfg.model):
        theta, bins = parameters(key, bases, labels)
        if key in READOUT:
            raw, counts = simulate(model, b, theta, {})
            beta = {k: correction(targets[k], theta[k], counts[k]) for k in sites("gin")[0]}
            z = raw + readout_increment(model, b, beta)
        else:
            beta = fit_layers(model, b, targets, theta, bins)
            z, _ = execute(model, b, key, theta, bins, beta)
        offset = bias(ref, z)
        out[key] = dict(beta=beta, offset=offset)
        cal[key] = output_error(ref, z+offset)
    return out, cal


@torch.no_grad()
def evaluate(model, cal, ids, batches, bases, plans):
    """各批只累积原始量，E 和逐层相对量在全部调试图上求比值。"""
    kind = model.cfg.model
    if model.training or "y" in cal or set(plans) != set(variants(kind)):
        raise ValueError("模型、无标签校准图或版本清单不符")
    base = bases["node"]
    ref, targets = trace(model, cal)
    labels = labels_for(cal, base, ids)
    # 图级激活的参考均值仅用于机制读数，不参与阈值或偏置选择。
    observers = {}
    for key, plan in plans.items():
        theta, bins = parameters(key, bases, labels)
        _, act = execute(model, cal, key, theta, bins, plan["beta"])
        observers[key] = PoolErrors(kind, cal, targets, act)
    del targets, act, ref, theta
    scores, layers, by_degree = defaultdict(list), defaultdict(dict), defaultdict(dict)
    targets_all, truth = [], []
    for selected, batch in batches:
        labels = labels_for(batch, base, selected)
        ref, targets = trace(model, batch)
        targets_all.append(ref)
        truth.append(batch.y)
        d = degree(batch)
        for key, plan in plans.items():
            theta, bins = parameters(key, bases, labels)
            z, act = execute(model, batch, key, theta, bins, plan["beta"])
            scores[key].append(z + plan["offset"])
            activation_totals(targets, act, {}, layers[key])
            observers[key](batch, targets, act)
            if kind == "gin":
                accumulate(by_degree[key], d, targets, act)
            del act, z, theta
    ref, y = torch.cat(targets_all), torch.cat(truth)
    results = {}
    for key, parts in scores.items():
        item = metrics(ref, y, torch.cat(parts))
        item.update(layers=layer_metrics(layers[key]), pool=observers[key].report())
        if kind == "gin":
            item["by_degree"] = degree_summary(by_degree[key], len(layers[key]))
        results[key] = item
    return results
