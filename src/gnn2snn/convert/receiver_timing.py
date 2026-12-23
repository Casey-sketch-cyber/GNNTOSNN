"""03e，固定原逐通道阈值。校准用整段输入，因果前向每次只看当前一步。"""
from contextlib import ExitStack
from time import perf_counter

import torch
from torch import nn

from gnn2snn.convert.diagnosis import bias
from gnn2snn.neurons import IntegrateAndFire
from gnn2snn.teachers.layers import incoming_sum

ARMS = ("A", "M", "R", "J")
CODES = (0, -1, 1, -2, 2, -4, 4)  # λ 的 8 倍，表中保存整数
SITES = tuple(f"blocks.{i}.mlp.{j}" for i in range(4) for j in (2, 5))


def check_inputs(model, theta):
    names = tuple(k for k, m in model.named_modules() if isinstance(m, nn.ReLU))
    if model.training or model.cfg.model != "gin" or names != SITES or set(theta) != set(SITES):
        raise ValueError("只允许四块标准 GIN 的八处 ReLU")
    for t in theta.values():
        if t.shape != (model.cfg.width,) or t.dtype not in (torch.float, torch.double):
            raise ValueError("需要逐通道阈值")
        if not torch.isfinite(t).all() or t.min() <= 0:
            raise ValueError("阈值必须为有限正数")


def check_size(n):
    if n <= 0 or 1536*n*n > torch.iinfo(torch.int64).max:
        raise ValueError("通道位置数越界，不能安全累加")


def target(currents, theta):
    if len(currents) != 4 or any(x.shape != currents[0].shape for x in currents):
        raise ValueError("需要同形的四步电流")
    total = sum(x.double() for x in currents)
    if not torch.isfinite(total).all():
        raise ValueError("输入电流非有限")
    q = ((total / theta.double()).clamp(0, 4) + .5).floor().to(torch.int16)
    return q, total


class Receiver:
    """每个实例仅服务一次四步前向。编码为零时直接使用原 IF。"""

    def __init__(self, theta, code):
        self.cell = IntegrateAndFire(theta)
        self.increment = None
        if code is not None:
            shift = theta * (code.to(theta) / 8)
            self.cell.voltage = self.cell.voltage - shift
            self.increment = shift / 4

    def step(self, x):
        return self.cell.step(x if self.increment is None else x + self.increment)


def fire(currents, theta, code):
    unit = Receiver(theta, code)
    events = [unit.step(x) for x in currents]
    return events, unit.cell.voltage


def cost(events, q, arm):
    """e_t=4N_t−tq。单个 e 的平方可放入 int16，各通道归约为 int64。"""
    check_size(len(q))
    if arm not in ARMS[1:] or len(events) != 4:
        raise ValueError("校准目标不符")
    n = torch.zeros_like(q, dtype=torch.int16)
    prefix = 0
    for t, event in enumerate(events, 1):
        n = n + event
        if t < 4 and arm != "R":
            e = 4*n - t*q
            prefix = prefix + (e.sum(0).square() if arm == "M" else e.square().sum(0))
    d = n - q
    final = d.sum(0).square() if arm == "M" else d.square().sum(0)
    return final if arm == "R" else 48*final + prefix


def choose(currents, theta, arm):
    q, _ = target(currents, theta)
    grid = torch.tensor(CODES, dtype=torch.int8, device=theta.device)
    scores = []
    for code in grid:
        events, v = fire(currents, theta, code)
        if not torch.isfinite(v).all():
            raise ValueError("候选电位非有限")
        scores.append(cost(events, q, arm))
    return grid[torch.stack(scores).argmin(0)]


def validate_plan(arm, codes, theta):
    if arm not in ARMS or codes.keys() != theta.keys():
        raise ValueError("锁表缺项")
    for k, item in codes.items():
        if item.dtype != torch.int8 or item.shape != theta[k].shape:
            raise ValueError("档位表格式错误")
        if not torch.isin(item, item.new_tensor(CODES)).all():
            raise ValueError("档位越界")
        if (k == SITES[0] or arm == "A") and item.any():
            raise ValueError("首处或参考臂必须为零")


@torch.no_grad()
def fit_codes(model, b, theta, arm):
    """依次固定每个位置，不回头修改上游。"""
    check_inputs(model, theta)
    if "y" in b or arm not in ARMS:
        raise ValueError("只能在无标签训练图上校准")
    codes = {k: torch.zeros_like(x, dtype=torch.int8) for k, x in theta.items()}
    if arm == "A":
        return codes
    xs = [model.embed(b.x)] * 4
    for i, block in enumerate(model.blocks):
        ys = [(1 + block.eps) * x + incoming_sum(x, b.edge_index) for x in xs]
        for j, mod in enumerate(block.mlp):
            if isinstance(mod, nn.ReLU):
                key = f"blocks.{i}.mlp.{j}"
                if key != SITES[0]:
                    codes[key] = choose(ys, theta[key], arm)
                events, _ = fire(ys, theta[key], codes[key])
                ys = [f * theta[key] for f in events]
            else:
                ys = [mod(y) for y in ys]
        xs = [x + y for x, y in zip(xs, ys, strict=True)]
    return codes


@torch.no_grad()
def simulate(model, b, theta, arm, codes, *, capture=False):
    """先完成逐步推理，随后才允许对捕获的电流计算 q。"""
    check_inputs(model, theta)
    validate_plan(arm, codes, theta)
    states, store = {}, {}

    def make(k):
        code = None if arm == "A" or k == SITES[0] else codes[k]
        states[k] = unit = Receiver(theta[k], code)
        if capture:
            store[k] = dict(currents=[], events=[])

        def step(module, args, output):
            x = args[0]
            event = unit.step(x)
            if capture:
                store[k]["currents"].append(x)
                store[k]["events"].append(event)
            return event * theta[k]
        return step

    with ExitStack() as hooks:
        for k, m in model.named_modules():
            if k in theta:
                hooks.enter_context(m.register_forward_hook(make(k)))
        z = sum(model(b) for _ in range(4)) / 4
    if not torch.isfinite(z).all():
        raise ValueError("非有限读出")
    for k, record in store.items():
        record["voltage"] = states[k].cell.voltage
    return z, store


def clock(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return perf_counter()


@torch.no_grad()
def calibrate(model, b, theta):
    if "y" in b:
        raise ValueError("校准批不得有标签")
    check_inputs(model, theta)
    start = clock(b.x.device)
    ref = model(b)
    end = clock(b.x.device)
    info = dict(teacher_seconds=end - start, nodes=b.num_nodes, arms={})
    plans = {}
    for arm in ARMS:
        t0 = clock(b.x.device)
        codes = fit_codes(model, b, theta, arm)
        t1 = clock(b.x.device)
        raw, _ = simulate(model, b, theta, arm, codes)
        offset = bias(ref, raw)
        if not torch.isfinite(offset).all():
            raise ValueError("平移非有限")
        t2 = clock(b.x.device)
        trials = 0 if arm == "A" else (len(SITES)-1)*len(CODES)
        unit = b.num_nodes * model.cfg.width * 4
        info["arms"][arm] = dict(search_seconds=t1-t0, readout_seconds=t2-t1, candidates=trials,
                                 candidate_steps=unit*trials, propagation_steps=unit*(0 if arm == "A" else 8),
                                 readout_steps=unit*8)
        plans[arm] = dict(codes=codes, offset=offset)
    return plans, info
