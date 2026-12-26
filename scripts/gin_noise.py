"""04h · 在评估模式的两处相加前，按通道测量局部屏蔽的条件方差。"""
from functools import partial

import torch
from spikingjelly.activation_based import layer
from torch import nn

P = 0.05
Q = P / (1 - P)
EPS = 1e-5
VIEWS = ("step", "mean")
SITES = ("norm1", "norm2")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def branch_terms(x, y, u=None, weight=None):
    """输入为节点或节点×时间合并后的二维双精度张量，返回一批的通道统计。"""
    require(x.ndim == 2 and x.shape == y.shape and x.numel() > 0, "相加形状不符")
    require((u is None) == (weight is None), "缺少前馈内层")
    ex, ey = x.mean(0), y.mean(0)
    dx, dy = x - ex, y - ey
    sx, sy = x.square().mean(0), y.square().mean(0)
    inner = torch.zeros_like(sy)
    if u is not None:
        require(u.ndim == 2 and u.size(0) == x.size(0), "前馈输入形状不符")
        # 两个掩码独立，外层除以保留概率使内层扰动的二阶矩乘 1+q。
        inner = (1 + Q) * Q * (weight.square() @ u.square().mean(0))
    return dict(mx=ex, my=ey, x2=sx, y2=sy, vx=dx.square().mean(0),
                vy=dy.square().mean(0), cov2=2 * (dx * dy).mean(0),
                total=(x + y).var(dim=0, correction=0), inner=inner)


class Moments:
    """合并不同节点数的批。保留批间均值产生的方差和协方差。"""

    def __init__(self):
        self.n = 0
        self.values = None

    def add(self, x, y, u=None, weight=None):
        batch = branch_terms(x, y, u, weight)
        n = x.shape[0]
        if self.n == 0:
            self.values = batch
        else:
            a = self.n / (n + self.n)
            b = n / (n + self.n)
            dx = batch["mx"] - self.values["mx"]
            dy = batch["my"] - self.values["my"]
            for k, value in batch.items():
                self.values[k] += b * (value - self.values[k])
            for k, adjust in (("vx", dx.square()), ("vy", dy.square()),
                              ("cov2", 2*dx*dy), ("total", (dx + dy).square())):
                self.values[k] += a*b*adjust
        self.n += n

    def export(self):
        require(self.n > 0, "空矩")
        v = self.values
        require(torch.isfinite(torch.stack(list(v.values()))).all(), "非有限矩")
        # 两路几乎抵消时，累计误差应按参与相加的项衡量。
        denom = v["vx"] + v["vy"]
        tol = 1e-12 + 1e-9*denom
        require(((v["total"] - (denom + v["cov2"])).abs() <= tol).all(), "残差方差恒等式不符")
        for left, right in ((v["x2"], v["vx"] + v["mx"].square()),
                            (v["y2"], v["vy"] + v["my"].square())):
            require(torch.allclose(left, right, rtol=1e-9, atol=1e-12), "方差恒等式不符")
        return {"n": self.n, **{k: t.tolist() for k, t in v.items()}}


def both_views(x, y, u, steps):
    """SpikingJelly 在一批的八步间共用掩码。平均后要先换特征再算矩。"""
    require(y.ndim == (3 if steps else 2), "时间维数错误")
    if steps:
        require(y.size(0) == steps, "步数不符")
        if x.ndim == 2:
            x = x.unsqueeze(0).expand_as(y)
    require(x.shape == y.shape and (u is None or u.shape[:-1] == y.shape[:-1]), "形状不一致")
    values = [None if t is None else t.double() for t in (x, y, u)]
    if not steps:
        return {"step": values, "mean": values}
    return {"step": [None if t is None else t.flatten(0, 1) for t in values],
            "mean": [None if t is None else t.mean(0) for t in values]}


def describe_bn(block):
    """只保留分布概况，不输出权重向量。"""
    result = {}
    for name in ("norm1", "norm2", "act.0.before", "ff.1.before"):
        if name.endswith("before") and not hasattr(block.get_submodule(name.removesuffix(".before")), "before"):
            continue
        bn = block.get_submodule(name)
        require(isinstance(bn, nn.BatchNorm1d) and bn.eps == EPS and not bn.training, "BN 不符")
        result[name] = {}
        for k, t in (("gamma", bn.weight), ("delta", bn.bias)):
            t = t.detach().double()
            quantiles = torch.quantile(t, t.new_tensor([.1, .5, .9])).tolist()
            result[name][k] = dict(mean=t.mean().item(), mean_abs=t.abs().mean().item(),
                                   p10=quantiles[0], p50=quantiles[1], p90=quantiles[2])
    return result


class Residuals:
    """钩子只读，核实记录的 x、y 恰是各次汇合的两个操作数。"""

    def __init__(self, model, steps):
        require(steps in (0, 8) and len(model.blocks) == 5, "强档层数或时间轴错误")
        require(not any(m.training for m in model.modules()), "只允许评估模式")
        self.steps = steps
        self.pending = {}
        self.handles = []
        self.records = {}
        self.bn = {}
        self.weights = {}
        for i, block in enumerate(model.blocks):
            self.bn[i] = describe_bn(block)
            self.weights[i] = block.ff[3].weight.detach().double()
            require(self.weights[i].shape == (60, 120), "前馈维度不符")
            for mod in (block.act[1], block.ff[2], block.ff[4]):
                require(isinstance(mod, layer.Dropout if steps else nn.Dropout) and mod.p == P,
                        "屏蔽类型或概率不符")
                if steps:
                    require(mod.step_mode == "m", "脉冲屏蔽必须共用八步掩码")
            self.records[i] = {s: {v: Moments() for v in VIEWS} for s in SITES}
        for i, block in enumerate(model.blocks):
            self.handles.append(block.register_forward_pre_hook(partial(self._start, i)))
            for tag, mod in (("first", block.act[1]), ("inner", block.ff[2]),
                             ("second", block.ff[4])):
                self.handles.append(mod.register_forward_hook(partial(self._save, i, tag)))
            for site in SITES:
                self.handles.append(block.get_submodule(site).register_forward_hook(
                    partial(self._collect, i, site)))

    def _start(self, i, mod, args):
        require(i not in self.pending, "上批记录未清空")
        self.pending[i] = {"x": args[0]}

    def _save(self, i, tag, mod, args, result):
        require(tag not in self.pending[i] and torch.equal(args[0], result), "屏蔽改变了评估输入")
        self.pending[i][tag] = result

    def _collect(self, i, site, mod, args, result):
        row = self.pending[i]
        second = site == "norm2"
        x = row.pop("x")
        y = row.pop("second" if second else "first")
        u = row.pop("inner") if second else None
        require(not row and y.shape[-1] == 60 and torch.equal(args[0], x + y), "残差和不符")
        require(x.shape == y.shape or (self.steps and not i and not second and x.ndim == 2),
                "意外的时间广播")
        for view, tensors in both_views(x, y, u, self.steps).items():
            self.records[i][site][view].add(*tensors, self.weights[i] if second else None)
        if second:
            del self.pending[i]
        else:
            row["x"] = result

    def close(self):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()

    def export(self):
        require(not self.pending, "残差记录不完整")
        return {str(i): {"bn": self.bn[i], **{
            s: {v: moments.export() for v, moments in site.items()}
            for s, site in block.items()}} for i, block in self.records.items()}
