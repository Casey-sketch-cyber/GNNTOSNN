"""任务 03a 的训练校准和分批指标，所有比值在整份划分上求。"""

from collections import defaultdict
from dataclasses import dataclass

import torch

from gnn2snn.convert.diagnosis import bias, resolve, trace
from gnn2snn.convert.intervene import observe
from gnn2snn.convert.measure import accumulate, calibrate, degree_summary
from gnn2snn.metrics import output_error
from gnn2snn.stage1 import degree, groups

GROUPS = ("channel", "degree", "random")
LAST = "blocks.3.mlp.5"


def variants(modes):
    return [(mode, group) for mode, selected in modes.items() for group in selected]


@dataclass
class Calibration:
    c: int
    q: float | None  # 03b 新阈值直接选档，不使用 q
    bounds: torch.Tensor
    tables: dict
    offsets: dict


@torch.no_grad()
def prepare(model, batch, ids, c, modes):
    if "y" in batch:
        raise ValueError("校准图不能有标签")
    bounds, tables, chosen, shifts = calibrate(model, batch, c, ids, [4], False, False)
    q = chosen["channel", 4]
    fixed = {group: table[q] for group, table in tables.items()}
    offsets = {}
    labels = groups(batch, bounds, c, "train", ids)
    ref = model(batch)
    for mode, group in variants(modes):
        if mode == "A":
            offsets[mode, group] = shifts[group, 4]
        else:
            theta = resolve(fixed[group], labels[group])
            z, _ = observe(model, batch, theta, mode, capture=False)
            offsets[mode, group] = bias(ref, z)
    return Calibration(c, q, bounds, fixed, offsets)


def activation_totals(reference, values, events, stats):
    """相对误差、相对偏置和两类终态的能量均以全节点为口径。"""
    for name, actual in values.items():
        target = reference[name]
        delta = actual - target
        energy = delta.square()
        raw = [energy.sum(dtype=torch.double), target.square().sum(dtype=torch.double),
               delta.sum(dtype=torch.double), target.sum(dtype=torch.double)]
        if name in events:
            raw.append(target.new_tensor(target.numel(), dtype=torch.double))
            for mask in events[name]:
                raw.extend((mask.sum(dtype=torch.double), (energy * mask).sum(dtype=torch.double)))
        sums = torch.stack(raw)
        stats[name] = stats.get(name, 0) + sums


def layer_metrics(stats):
    def ratio(n, d):
        return n / d if d else None

    result = {}
    for name, x in stats.items():
        error, scale, diff, act, *rest = x.tolist()
        row = dict(error=ratio(error, scale), bias=ratio(diff, act))
        if rest:
            n, early, ee, late, le = rest
            row.update(early=early/n, late=late/n, early_energy=ratio(ee, scale),
                       late_energy=ratio(le, scale))
        result[name] = row
    return result


def metrics(ref, labels, z):
    pred, top = ref.argmax(1), z.argmax(1)
    correct = (pred == labels).sum().item()
    accuracy = 100 * (top == labels).sum().item() / len(top)
    centered = ref - ref.mean(1, keepdim=True)
    return dict(error=output_error(ref, z), accuracy=accuracy, drop=100*correct/len(top)-accuracy,
                agreement=(pred == top).sum().item()/len(top),
                centered_error=output_error(centered, z-z.mean(1, keepdim=True))
                if centered.square().sum() else None)


@torch.no_grad()
def measure(model, batches, split, plan, modes, *, channel_observer=None):
    if split not in ("train", "val"):
        raise ValueError(split)
    scores, layers, by_degree = defaultdict(list), defaultdict(dict), {}
    gin = model.cfg.model == "gin"
    for ids, batch in batches:
        ref, targets = trace(model, batch)
        scores["ref"].append(ref)
        scores["labels"].append(batch.y)
        labels = groups(batch, plan.bounds, plan.c, split, ids)
        for mode, group in variants(modes):
            key = mode, group
            theta = resolve(plan.tables[group], labels[group])
            events = {}
            monitor = {4: lambda _, flags: events.update(flags)} if gin and mode == "A" else None
            watch = channel_observer if key == ("A", "channel") else None
            z, values = observe(model, batch, theta, mode, capture=gin or watch is not None,
                                monitor=monitor)
            if watch is not None:
                watch(batch, targets, values)
            scores[key].append(z + plan.offsets[key])
            if gin:
                activation_totals(targets, values, events, layers[key])
                if key == ("A", "channel"):
                    accumulate(by_degree, degree(batch), targets, values)
            del z, values, events, theta
    ref = torch.cat(scores.pop("ref"))
    y = torch.cat(scores.pop("labels"))
    rows = {}
    for (mode, group), chunks in scores.items():
        row = metrics(ref, y, torch.cat(chunks))
        if gin:
            row["layers"] = layer_metrics(layers[mode, group])
        if (mode, group) == ("A", "channel") and by_degree:
            row["by_degree"] = degree_summary(by_degree, len(by_degree) - 1)
        rows.setdefault(mode, {})[group] = row
    return rows
