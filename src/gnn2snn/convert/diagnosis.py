"""固定教师上的阶段 1 体检。按模块名绑定阈值，仿真状态不跨批。"""
from contextlib import ExitStack
import torch
from torch import nn
from gnn2snn.neurons import IntegrateAndFire

QS = (0.90, 0.95, 0.98, 0.99, 0.995, 0.999, 1.0)


def sites(model):
    extra = set()
    if model.cfg.model != "mlp":
        extra.add("embed")
        for i in range(len(model.blocks)):
            if model.cfg.plus:
                extra.update(f"blocks.{i}.{norm}" for norm in ("norm1", "norm2"))
            else:
                extra.add(f"blocks.{i}")
    for name, module in model.named_modules():
        if name in extra or isinstance(module, nn.ReLU):
            yield name, module, name in extra


def forward(model, batch, callback):
    def hook(name, extra):
        return lambda layer, args, out: callback(name, extra, args[0], out)
    with ExitStack() as stack:
        for name, module, extra in sites(model):
            stack.enter_context(module.register_forward_hook(hook(name, extra)))
        return model(batch)


def trace(model, batch, clip=False):
    values = {}
    def record(name, extra, x, out):
        values[name] = out.clamp_min(0) if extra else out
        if clip and extra:
            return values[name]
    return forward(model, batch, record), values


def quantiles(values, group, qs=QS):
    tables = {}
    for name, x in values.items():
        q = x.new_tensor(qs)
        if group is None or name.startswith("head.") or not group.any():
            tables[name] = torch.quantile(x, q, dim=0)
        else:
            rows = [x[group == i] for i in range(4)]
            tables[name] = torch.stack([torch.quantile(r if len(r) else x, q, dim=0)
                                        for r in rows], 1)
        tables[name].clamp_min_(1e-3)
    return {q: {k: v[i] for k, v in tables.items()} for i, q in enumerate(qs)}


def resolve(table, group):
    return {k: v[group] if v.ndim == 2 else v for k, v in table.items()}


def bias(ref, output):
    return (ref - output).mean(0)


def approx(model, batch, theta, t=None):
    def apply(name, extra, x, out):
        if not extra:
            v = theta[name]
            if t is None:
                return torch.minimum(out, v)
            return v / t * (t * x / v + .5).floor().clamp_(0, t)
    return forward(model, batch, apply)


def simulate(model, batch, theta, steps, copy=False, capture=None):
    cells = {name: IntegrateAndFire(theta[name]) for name, _, extra in sites(model)
             if copy or not extra}
    total, results = 0, {}
    def fire(name, extra, x, out):
        if name in cells:
            value = cells[name].step(out if extra else x) * theta[name]
            if capture is not None and tick <= 4 and not extra and not name.startswith("head."):
                capture[name] = capture.get(name, 0) + value / 4
            return value
    with ExitStack() as stack:
        def hook(name, extra):
            return lambda layer, args, out: fire(name, extra, args[0], out)
        for name, module, extra in sites(model):
            if name in cells:
                stack.enter_context(module.register_forward_hook(hook(name, extra)))
        for tick in range(1, max(steps)+1):
            total = total + model(batch)
            if tick in steps:
                results[tick] = total / tick
    return results
