"""04o 图级读出与封闭矩阵。筛选只接收两次 V 的整数计数。"""
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from spikingjelly.activation_based import surrogate
from torch import nn
from torch_geometric.nn import global_mean_pool

from gin_dose import build as standard, for_card
from gin_learn import parameters
from gin_mechanism import BranchDropout, Static
from gin_noise import require
from gin_study import Params
from gnn2snn.direct_train.network import Steps
from gnn2snn.teachers.state import seed_all
from if_scale_data import Probe

LOCK = "12436a8fe1eb254324178024a56630588a03263b"
PLANS = {"tasks/04o-gcn-readout.md":
         "b06110362d9c356a7633fd2a534dbc5b6a531d9d51400d4fd21682379a718398",
         "tasks/04o-neighbor-sync.md":
         "732c49308805b3e52f6d8c977b516a16a6c4fced15fdc0e8ad26445de5697566"}
TAGS = ("IO", "IL", "ID", "IH", "RO", "RL", "ZO", "ZL")
SEARCH = ("IL", "ZO", "ZL", "RO", "RL")
SMALL = tuple(range(1111, 1119))
LARGE = SMALL+tuple(range(1119, 1127))
DEV = (1101, 1102)
BASE = tuple(t+"0" for t in TAGS)
MAIN = ("IO0", "IL0", "IL*", "RO*", "RL*")


def grid(tag):
    if tag not in SEARCH:
        return [(0, 0)]
    return [(p, d) for p in (0, 10, 20) for d in ((0, 1, 3) if tag[0] == "R" else (0, 1))]


@dataclass(frozen=True)
class Run:
    tag: str
    percent: int
    l2: int
    seed: int
    family = "gcn"

    def __post_init__(self):
        require(self.tag in TAGS and all(type(x) is int for x in (self.percent, self.l2, self.seed))
                and (self.percent, self.l2) in grid(self.tag)
                and (self.seed in DEV and self.tag in SEARCH or self.seed in SMALL
                     or self.seed in LARGE and self.tag in ("IO", "IL", "RO", "RL")), "未登记的训练")

    @property
    def stage(self):
        return "screen" if self.seed in DEV else "confirm"

    @property
    def key(self):
        return f"read-{self.tag}-p{self.percent:02d}-w{self.l2}-s{self.seed}"

    @property
    def arm(self):
        return self.tag

    @property
    def kind(self):
        return {"I": "s", "R": "a", "Z": "grid"}[self.tag[0]]

    @property
    def steps(self):
        return 8 if self.kind == "s" else 0

    @property
    def params(self):
        return Params(4., self.l2*1.e-4, self.percent/100., None if self.kind == "a" else 4.)

    @property
    def config_path(self):
        return Path("configs/cifar10-sp/gcn.json")

    def config(self):
        return replace(Probe("gcn", "s" if self.steps else "a", 1001).config(),
                       decay=self.params.decay)


def screen():
    return [Run(t, p, w, s) for t in SEARCH for p, w in grid(t) for s in DEV]


def choose(counts):
    require(set(counts) == {j.key for j in screen()} and all(
        type(v) is int and 0 <= v <= 5000 for v in counts.values()), "筛选 V 数值或清单不符")
    return {t: list(min(grid(t), key=lambda pw: (
        -sum(counts[Run(t, *pw, s).key] for s in DEV), *pw))) for t in SEARCH}


def panel(selected, extra):
    require(type(extra) is bool and set(selected) == set(SEARCH)
            and all(tuple(selected[k]) in grid(k) for k in SEARCH), "确认表配方不符")
    groups = {}
    for key in BASE+tuple(t+"*" for t in SEARCH):
        t = key[:2]
        p, d = selected[t] if key.endswith("*") else (0, 0)
        groups[key] = [Run(t, p, d, s) for s in (LARGE if extra and key in MAIN else SMALL)]
    return groups


def confirm(selected, extra):
    groups = panel(selected, extra)
    first = [j for group in groups.values() for j in group[:8]]
    last = [j for name in MAIN for j in groups[name][8:]]
    return list(dict.fromkeys(first+last))


def waves(group, card):
    runs = for_card(group, card)
    require(len(runs) and len(runs) % 4 == 0 and len(runs)*2 == len(group), "四路任务不平衡")
    return [runs[i:i+4] for i in range(0, len(runs), 4)]


def profiles(card):
    return [for_card([Run(t, *(grid(t)[-1]), s) for s in SMALL], card) for t in TAGS]


class MeanFirst(nn.Module):
    """保留主体参数的原名。读出端先消除时间维，避免把 [T,B,D] 交给连续 MLP。"""

    def __init__(self, model, tag):
        super().__init__()
        self.cfg, self.blocks, self.embed = model.cfg, model.blocks, model.embed
        self.no_direct = tag == "ID"
        if tag == "IH":
            self.head = model.head
            self.head[1], self.head[3] = nn.ReLU(), nn.ReLU()
        else:
            self.head = nn.Linear(self.cfg.width, self.cfg.classes)
        self.memories = [m.node for m in self.blocks.modules() if isinstance(m, Steps)]

    def forward(self, batch):
        for node in self.memories:
            node.reset()
        x = x0 = self.embed(batch.x)
        for block in self.blocks:
            x = block(x, batch.edge_index)
        if self.no_direct:
            x = x-x0
        pooled = global_mean_pool(x, batch.batch, batch.num_graphs)
        return self.head(pooled.mean(0) if pooled.ndim == 3 else pooled)


def build(job, cfg):
    require(isinstance(job, Run) and cfg == job.config(), "模型与登记不符")
    model = standard(job, cfg)
    if job.tag[1] != "O":
        model = MeanFirst(model, job.tag)
    n = 6 if job.tag[1] == "O" else 4
    spikes = [m for m in model.modules() if isinstance(m, Steps)]
    static = [m for m in model.modules() if isinstance(m, Static)]
    drops = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    require(len(spikes) == (n if job.steps else 0) and all(
        m.steps == 8 and m.node.v_threshold == 4. and m.node.v_reset is None
        and not m.node.detach_reset and type(m.node.surrogate_function) is surrogate.ATan
        and m.node.surrogate_function.alpha == 2. for m in spikes), "IF 变化")
    require(len(static) == (n if job.kind == "grid" else 0) and all(
        m.variant == "grid" and m.threshold == 4. for m in static), "九档变化")
    require(len(drops) == (4 if job.percent else 0) and all(
        type(m) is BranchDropout and m.p == job.percent/100 and m is model.blocks[i].relu[1]
        for i, m in enumerate(drops)), "屏蔽变化")
    return model


def initial(group):
    """不同配方共用主体和相同形状的图级头，逐参数核对。"""
    anchors, hashes = {}, {}
    for job in group:
        seed_all(job.seed)
        model = build(job, job.config())
        for name, param in model.named_parameters():
            ref = anchors.setdefault((job.seed, name), param.detach().clone())
            require(torch.equal(ref, param), "同编号初值不符 "+job.key+" "+name)
        hashes[job.key] = parameters(model)[1]
    require(len(hashes) == len(group), "重复训练任务")
    return hashes
