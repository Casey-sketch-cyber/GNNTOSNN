"""04i · 观测冻结的 FP32 前向。FP64 累加，每张图等权，不保留单图记录。"""
from functools import partial

import numpy as np
import torch

from gin_noise import require


def slices(ptr, edges):
    """保持有向记录及原来的重数，即使不同图的边交错存放也不改变定义。"""
    require(ptr.ndim == 1 and len(ptr) >= 2 and ptr[0] == 0 and np.all(np.diff(ptr) >= 2)
            and edges.ndim == 2 and edges.shape[0] == 2 and edges.dtype.kind in "iu"
            and ptr.dtype.kind in "iu" and edges.size and edges.min() >= 0
            and edges.max() < ptr[-1] and np.all(edges[0] != edges[1]), "无效图、边或自环")
    groups = np.searchsorted(ptr[1:], edges[0], side="right")
    result = []
    for i, (start, end) in enumerate(zip(ptr[:-1], ptr[1:], strict=True)):
        src, dst = edges[:, groups == i] - start
        require(len(src) and dst.min() >= 0 and dst.max() < end-start, "无边或跨图边")
        result.append((start, end, src, dst))
    return result


def per_graph(x, src, dst):
    """输入 [节点, 通道] 或 [步, 节点, 通道]。第零项是先平均时间的主口径。"""
    x = np.asarray(x, dtype=np.float64)
    require(x.ndim in (2, 3) and x.shape[-2] >= 2 and x.shape[-1] and np.isfinite(x).all(),
            "特征无效")
    if x.ndim == 2:
        x = x[None]
    else:
        x = np.concatenate((x.mean(0, keepdims=True), x))
    n = x.shape[1]
    mu = x.mean(1)
    v = np.square(x - mu[:, None, :]).mean(1)
    q = np.square(x).mean(1)
    active = v > 1e-12 * q
    # 只计算原边的平方差。不生成全节点对，不使用易相消的 E[x²]−E[x]²。
    diff = x[:, src, :] - x[:, dst, :]
    np.square(diff, out=diff)
    r = np.divide(diff.mean(1), (2*n/(n-1))*v, out=np.zeros_like(v), where=active)
    require(np.isfinite(r).all() and np.isfinite(q).all(), "空间统计非有限")
    return mu, v, active, r


class Spatial:
    """逐图更新图均值的 Welford 总体方差。R⁺ 先在图内对有效通道平均。"""

    def __init__(self, steps, width):
        self.shape = (1 + steps, width)
        self.graphs = self.nodes = self.edges = 0
        self.mu, self.m2, self.w, self.r = (np.zeros(self.shape) for _ in range(4))
        self.active = np.zeros(self.shape, dtype=np.int64)
        self.valid = np.zeros(1 + steps, dtype=np.int64)
        self.positive = np.zeros(1 + steps)

    def add(self, x, parts):
        for start, end, src, dst in parts:
            mu, v, active, r = per_graph(x[..., start:end, :], src, dst)
            require(mu.shape == self.shape, "时间或通道维不符")
            self.graphs += 1
            self.nodes += int(end-start)
            self.edges += len(src)
            delta = mu - self.mu
            self.mu += delta/self.graphs
            self.m2 += delta*(mu - self.mu)
            self.w += v
            self.r += r
            self.active += active
            available = active.sum(1)
            self.valid += available > 0
            self.positive += r.sum(1)/np.maximum(1, available)

    def finish(self):
        n = self.graphs
        require(n > 0, "观测为空")
        # 留下时间、通道级汇总供独立复核。无图级均值或预测。
        return dict(graphs=n, nodes=self.nodes, edges=self.edges, width=self.shape[1],
                    rows=[dict(active=self.active[t].tolist(), r=(self.r[t]/n).tolist(),
                               w=(self.w[t]/n).tolist(), b=(self.m2[t]/n).tolist(),
                               valid=int(self.valid[t]),
                               positive=float(self.positive[t]/n) if self.valid[t] == n else None)
                          for t in range(self.shape[0])])


def locations(family):
    return ["embed", *(f"block{i+1}" for i in range(4 if family == "gin" else 5)), "sent"]


class Observer:
    def __init__(self, model, case):
        self.family = case.family
        self.sites = locations(case.family)
        self.stats = {s: Spatial(0 if s == "embed" else case.steps, case.config().width)
                      for s in self.sites}
        self.handles = []
        self.attach("embed", model.embed)
        for i, block in enumerate(model.blocks):
            self.attach(f"block{i+1}", block)
        # 最后一次真实发送。标准 GIN 直接发送块输入，强档取整道门的输出。
        if case.family == "gin":
            self.handles.append(model.blocks[-1].register_forward_pre_hook(self.sent))
        else:
            self.attach("sent", model.blocks[-1].conv.gate)

    def attach(self, site, module):
        self.handles.append(module.register_forward_hook(partial(self.record, site)))

    def begin(self, batch):
        require(batch.y is None and batch.x.dtype == torch.float32
                and batch.ptr[-1].item() == len(batch.x), "评估输入须为无标签 FP32")
        self.parts = slices(batch.ptr.numpy(), batch.edge_index.numpy())
        self.seen = set()

    def sent(self, module, inputs):
        self.record("sent", module, inputs, inputs[0])

    def record(self, site, module, inputs, output):
        require(site not in self.seen and not module.training and output.device.type == "cpu"
                and output.dtype == torch.float32 and output.shape[-2] == self.parts[-1][1],
                "位置重复、设备或状态不符")
        self.seen.add(site)
        if site != "sent" or self.family != "gin":
            self.stats[site].add(output.detach().numpy(), self.parts)
        if site == self.sites[-3]:
            self.before = output
        if site == "sent" and self.family == "gin":
            require(output is self.before, "标准档所发送的并非倒数第二块输出")

    def end(self):
        require(self.seen == set(self.sites), "观测位点不齐")
        self.parts = self.before = None

    def close(self):
        for hook in self.handles:
            hook.remove()

    def export(self):
        return {s: self.stats[self.sites[-3] if self.family == "gin" and s == "sent" else s].finish()
                for s in self.sites}
