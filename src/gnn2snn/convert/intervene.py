"""任务 03a。只在固定教师上做前向干预，不给教师添加可训练状态。"""

from contextlib import ExitStack, contextmanager

import torch
from torch import nn

from gnn2snn.neurons import IntegrateAndFire


@contextmanager
def _activation_hooks(model, theta, mode, steps, capture, telemetry):
    """每次进入都新建膜电位。预计算均值时也从相同初态开始。"""
    cells, totals, counts = {}, {}, {}
    last = f"blocks.{len(model.blocks) - 1}."

    def hook(name):
        def apply(layer, inputs, out):
            current = inputs[0]
            if mode == "Q":
                v = theta[name]
                value = v / steps * (steps * current / v + .5).floor().clamp_(0, steps)
            elif name in cells:
                cell = cells[name]
                spike = cell.step(current)
                value = spike * cell.threshold
                if telemetry:
                    if name not in counts:
                        counts[name] = torch.zeros_like(value)
                    counts[name].add_(spike)
            else:
                value = out
            if capture:
                if name not in totals:
                    totals[name] = torch.zeros_like(value)
                totals[name].add_(value)
            return value
        return apply

    with ExitStack() as hooks:
        for name, module in model.named_modules():
            if not isinstance(module, nn.ReLU):
                continue
            if mode != "Q" and (mode != "L" or name.startswith(last)):
                cells[name] = IntegrateAndFire(theta[name])
            hooks.enter_context(module.register_forward_hook(hook(name)))
        yield cells, totals, counts


def mean_inputs(model, batch, theta, steps, cuts):
    """依次平均块输入。每一段从前一处干预后的恒定特征开始。

    只保存均值，内存不随 T 增长。最终重放整网以保留每个块自己的读出。
    """
    x = model.embed(batch.x)
    fixed, start = {}, 0
    for end in cuts:
        if end < start or end >= len(model.blocks) or end in fixed:
            raise ValueError("干预位置必须按拓扑顺序且不重复")
        if end > start:
            total = torch.zeros_like(x)
            with _activation_hooks(model, theta, "A", steps, False, False):
                for _ in range(steps):
                    h = x
                    for j in range(start, end):
                        h = model.blocks[j](h, batch.edge_index)
                    total.add_(h)
            x = total / steps
        fixed[end] = x
        start = end
    return fixed


def _replace(x):
    return lambda module, args: (x, *args[1:])


@torch.no_grad()
def observe(model, batch, theta, mode, steps=4, *, capture=True, monitor=None):
    """monitor 在指定时间步接收累计输出均值和终态指示量。"""
    if model.training or mode not in ("A", "B", "C", "Q", "L") or steps < 1:
        raise ValueError("要求评估模式、合法干预和正时间步")
    if model.cfg.model == "mlp" and mode not in ("A", "Q"):
        raise ValueError("MLP 只做 A、Q")
    if mode in ("C", "L") and model.cfg.model != "gin":
        raise ValueError("C、L 只用于标准 GIN")
    if monitor and (mode != "A" or not all(0 < t <= steps for t in monitor)):
        raise ValueError("终态检查仅用于 A 的有效步数")
    n = len(model.blocks)
    cuts = {"B": range(n-2, n), "C": range(1, n)}.get(mode, ())
    fixed = mean_inputs(model, batch, theta, steps, cuts) if cuts else {}
    length = 1 if mode == "Q" else steps
    with ExitStack() as hooks:
        for j, x in fixed.items():
            hooks.enter_context(model.blocks[j].register_forward_pre_hook(_replace(x)))
        cells, totals, counts = hooks.enter_context(
            _activation_hooks(model, theta, mode, steps, capture, bool(monitor)))
        total = 0
        for tick in range(1, length+1):
            total = total + model(batch)
            if monitor and tick in monitor:
                events = {}
                for k, cell in cells.items():
                    events[k] = ((cell.voltage < 0) & (counts[k] > 0),
                                 (cell.voltage >= cell.threshold) & (counts[k] < tick))
                monitor[tick](total / tick, events)
    return total / length, {k: v / length for k, v in totals.items()}
