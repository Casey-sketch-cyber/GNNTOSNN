"""03c。只替换直接送入图读出的激活阈值目标，保留未受影响的锁定前缀。"""

import torch

from gnn2snn.convert.attribution import GROUPS, Calibration, measure
from gnn2snn.convert.diagnosis import bias, resolve, trace
from gnn2snn.convert.if_threshold import _fit, choose
from gnn2snn.convert.intervene import observe
from gnn2snn.convert.pool_search import choose_pooled
from gnn2snn.metrics import output_error
from gnn2snn.stage1 import degree, groups, limits


def sites(kind):
    if kind == "gin":
        return tuple(f"blocks.{j}.mlp.5" for j in range(4)), ("blocks.0.mlp.2",)
    if kind == "mlp":
        return ("embed.7",), ("embed.1", "embed.3", "embed.5")
    raise ValueError(kind)


@torch.no_grad()
def calibrate_pool(model, batch, ids, c, old, locked=None):
    if model.training or "y" in batch or c != old.c or not torch.equal(limits(degree(batch)), old.bounds):
        raise ValueError("只接受评估模式与原无标签校准图及组界")
    kind = model.cfg.model
    selected, prefix = sites(kind)
    ref, targets = trace(model, batch)
    labels = groups(batch, old.bounds, c, "train", ids)
    tables, choices, offsets, errors = {}, {}, {}, {}

    def select(name, xs, target, label):
        if locked is not None and name in prefix:
            return locked["new"]["tables"][g][name], locked["levels"][g][name]
        if name in selected:
            return choose_pooled(xs, target, label, batch, mean=kind == "mlp")
        return choose(xs, target, label)

    for g in GROUPS:
        label = labels[g] if old.bounds.numel() else None
        tables[g], choices[g] = _fit(model, batch, targets, label, selector=select)
        theta = resolve(tables[g], label)
        z, _ = observe(model, batch, theta, "A", capture=False)
        shift = offsets["A", g] = bias(ref, z)
        errors[g] = output_error(ref, z + shift)
    return Calibration(c, None, old.bounds, tables, offsets), choices, errors


def pooled(batch, tensor, mean):
    sums = tensor.new_zeros((batch.num_graphs, tensor.size(1)), dtype=torch.double)
    sums.index_add_(0, batch.batch, tensor.double())
    return sums / batch.ptr.diff()[:, None] if mean else sums


class PoolErrors:
    """每一处使用自己的 256 张校准图均值。去均值后仍以原教师池化能量为分母。"""

    def __init__(self, kind, cal, ref, actual):
        self.keys, _ = sites(kind)
        self.mean = kind == "mlp"
        self.offset = {k: pooled(cal, actual[k], self.mean).mean(0) -
                       pooled(cal, ref[k], self.mean).mean(0) for k in self.keys}
        self.totals = {k: v.new_zeros(3) for k, v in self.offset.items()}

    def __call__(self, batch, ref, actual):
        for k in self.keys:
            y = pooled(batch, ref[k], self.mean)
            diff = pooled(batch, actual[k], self.mean) - y
            self.totals[k] += torch.stack([diff.square().sum(),
                                           (diff-self.offset[k]).square().sum(), y.square().sum()])

    def report(self):
        rows = {}
        for k, values in self.totals.items():
            raw, residual, energy = values.tolist()
            if not energy > 0:
                raise ValueError("图级激活分母为零")
            rows[k] = dict(raw=raw/energy, corrected=residual/energy)
        return rows


@torch.no_grad()
def readout(model, cal, batches, plan, *, channel_only=False):
    if model.training or "y" in cal:
        raise ValueError("校准只用无标签训练图")
    _, ref = trace(model, cal)
    _, actual = observe(model, cal, plan.tables["channel"], "A")
    observer = PoolErrors(model.cfg.model, cal, ref, actual)
    selected = ("channel",) if channel_only else GROUPS
    methods = measure(model, batches, "train", plan, {"A": selected},
                      channel_observer=observer)["A"]
    return methods, observer.report()
