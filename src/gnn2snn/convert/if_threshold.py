"""任务 03b。冻结教师，逐个 ReLU 在校准图的真实四步电流上选择阈值。"""

import math

import torch
from torch import nn
from torch_geometric.nn import global_mean_pool

from gnn2snn.convert.attribution import GROUPS, Calibration
from gnn2snn.convert.diagnosis import bias, resolve, trace
from gnn2snn.convert.intervene import observe
from gnn2snn.metrics import output_error
from gnn2snn.neurons import IntegrateAndFire
from gnn2snn.stage1 import degree, groups, limits
from gnn2snn.teachers.layers import incoming_sum


def grid(peak):
    # 相隔四档精确倍半，避免数学上并列的候选被幂运算的舍入错开。
    scale = [math.ldexp(2 ** (-(k % 4) / 4), -(k // 4)) for k in range(33)]
    return (peak.new_tensor(scale)[:, None] * peak).clamp_min_(1e-3)


def _best(currents, target, candidates):
    """每块只展开有限个候选，阈值维在前，样本维在中间。"""
    losses = []
    size = min(8, max(1, 8_000_000 // target.numel()))
    for theta in candidates.split(size):
        level = theta[:, None, :]
        voltage = level * .5
        count = torch.zeros_like(voltage)
        for x in currents:
            voltage = voltage + x
            spike = voltage >= level
            voltage = voltage - spike * level
            count = count + spike
        diff = level.double() * (count / 4) - target.double()
        losses.append(diff.square_().sum(1))
    loss = torch.cat(losses)
    if not torch.isfinite(loss).all():
        raise ValueError("候选误差非有限")
    return loss.argmin(0)  # 首个最小值，即最小 k


def choose(currents, target, group):
    """网格用全体教师激活的峰值。分组只改变上游电流和本处累积误差的样本。"""
    if len(currents) != 4 or target.ndim != 2 or not target.numel():
        raise ValueError("要求四步和非空的二维激活")
    if any(x.shape != target.shape or not torch.isfinite(x).all() for x in currents):
        raise ValueError("电流形状不符或非有限")
    if not torch.isfinite(target).all() or (target < 0).any():
        raise ValueError("教师激活无效")
    candidates = grid(target.amax(0))
    if group is None:
        k = _best(currents, target, candidates)
        return candidates.gather(0, k[None])[0], k
    if group.shape != (len(target),) or ((group < 0) | (group > 3)).any():
        raise ValueError("分组编号不符")
    rows, fallback = [], None
    for i in range(4):
        ids = torch.where(group == i)[0]
        if len(ids):
            rows.append(_best([x.index_select(0, ids) for x in currents],
                              target.index_select(0, ids), candidates))
        else:
            if fallback is None:
                fallback = _best(currents, target, candidates)
            rows.append(fallback)
    k = torch.stack(rows)
    return candidates.gather(0, k), k


def _fit(model, batch, targets, group, *, selector=None):
    table, choices = {}, {}

    def sequential(layers, prefix, xs, labels):
        for i, module in enumerate(layers):
            if not isinstance(module, nn.ReLU):
                xs = [module(x) for x in xs]
                continue
            name = f"{prefix}.{i}"
            if selector is None:
                theta, k = choose(xs, targets[name], labels)
            else:
                theta, k = selector(name, xs, targets[name], labels)
            table[name], choices[name] = theta, k
            level = theta if labels is None else theta[labels]
            cell = IntegrateAndFire(level)
            xs = [cell.step(x) * level for x in xs]
        return xs

    if model.cfg.model == "gin":
        xs = [model.embed(batch.x)] * 4
        for i, block in enumerate(model.blocks):
            currents = [(1 + block.eps) * x + incoming_sum(x, batch.edge_index) for x in xs]
            ys = sequential(block.mlp, f"blocks.{i}.mlp", currents, group)
            xs = [x + y for x, y in zip(xs, ys, strict=True)]
    elif model.cfg.model == "mlp":
        xs = sequential(model.embed, "embed", [batch.x] * 4, group)
        means = [global_mean_pool(x, batch.batch, batch.num_graphs) for x in xs]
        sequential(model.head, "head", means, None)
    else:
        raise ValueError("只支持原图与指定入度的 GIN、原图 MLP")
    if set(table) != {n for n, m in model.named_modules() if isinstance(m, nn.ReLU)}:
        raise ValueError("未覆盖全部 ReLU")
    return table, choices


@torch.no_grad()
def fit_thresholds(model, batch, ids, c, old):
    if model.training or "y" in batch or c != old.c:
        raise ValueError("要求评估模式和同一种子无标签校准图")
    if not torch.equal(limits(degree(batch)), old.bounds):
        raise ValueError("与原入度组界不一致")
    ref, targets = trace(model, batch)
    tables, levels, offsets, errors = {}, {}, {}, {"new": {}, "old": {}}
    labels = groups(batch, old.bounds, c, "train", ids)
    for g in GROUPS:
        label = labels[g] if old.bounds.numel() else None
        tables[g], levels[g] = _fit(model, batch, targets, label)
        for name, table in [("new", tables[g]), ("old", old.tables[g])]:
            z, _ = observe(model, batch, resolve(table, label), "A", capture=False)
            if name == "new":
                offsets["A", g] = bias(ref, z)
            shift = (offsets if name == "new" else old.offsets)["A", g]
            errors[name][g] = output_error(ref, z + shift)
    return Calibration(c, None, old.bounds, tables, offsets), levels, errors
