"""04p 在原始标准图模型上替换图读出。任务书中的每一行只定义一次。"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import nn
from torch_geometric.nn import global_add_pool, global_mean_pool

from gin_dose import build as backbone
from gin_learn import parameters
from gin_mechanism import BranchDropout, Static, temperature
from gin_noise import require
from gin_study import Params, StudyConfig
from gnn2snn.config import Config
from gnn2snn.direct_train.network import Steps
from gnn2snn.teachers.state import seed_all

PLAN = Path("tasks/04p-layer-heads.md")
LOCK = "e0406b23efb9ba293fb90da41304c32cefdc948e"
SEEDS = tuple(range(1211, 1219))
# 每路固定一个编号。同一批先完成关键对照，再补机制和 GIN 参照。
TAGS = tuple("IL IM IX RM RL ZM ZL IS RS ZS IT RT ZT IO ROa RLa RMa RSa IU GI GZ GR GRa".split())


@dataclass(frozen=True)
class Job:
    tag: str
    seed: int
    stage = "development"

    def __post_init__(self):
        require(self.tag in TAGS and self.seed in SEEDS, "配置或编号未登记")

    @property
    def key(self):
        return f"head-{self.tag}-s{self.seed}"

    @property
    def family(self):
        return "gin" if self.tag.startswith("G") else "gcn"

    @property
    def kind(self):
        return {"I": "s", "Z": "grid", "R": "a"}[self.tag[int(self.family == "gin")]]

    @property
    def steps(self):
        return 8 if self.kind == "s" else 0

    @property
    def percent(self):
        if self.tag == "GRa":
            return 30
        if self.family == "gin" or self.tag.endswith("T"):
            return 20
        return 10 if self.tag.endswith("a") else 0

    @property
    def params(self):
        wd = {0: 1, 10: 1 if self.tag == "ROa" else 3, 20: 0, 30: 1}[self.percent]
        return Params(2. if self.tag == "GRa" else 4., wd*1e-4, self.percent/100,
                      None if self.kind == "a" else 4.)

    @property
    def config_path(self):
        return Path("configs/cifar10-sp")/(self.family+".json")

    def config(self):
        base = Config.load(self.config_path)
        require(base.model == self.family and not base.dropout and base.layers == 4
                and base.batch_size == 128 and base.lr == .001, "基础配置变化")
        return StudyConfig(**asdict(replace(base, lr=base.lr*self.params.factor)),
                           decay=self.params.decay, short=False)


class LayerHeads(nn.Module):
    """L 与 M/X 的末层头共用初值。只把打分提前或复制，不改变消息或残差。"""

    def __init__(self, original, mode):
        super().__init__()
        self.cfg, self.embed, self.blocks = original.cfg, original.embed, original.blocks
        self.memories = [m.node for m in self.blocks.modules() if isinstance(m, Steps)]
        self.mode = mode
        self.pool = global_add_pool if mode in "UST" else global_mean_pool
        self.heads = nn.ModuleList(nn.Linear(self.cfg.width, self.cfg.classes)
                                   for _ in range(1 if mode == "L" else 5))
        self.scale = 100. if mode in "ST" else 1.

    def forward(self, batch):
        for node in self.memories:
            node.reset()
        groups, size = batch.batch, batch.num_graphs
        x = self.embed(batch.x)
        separate = self.mode not in "LX"
        if separate:
            score = self.heads[1](self.pool(x, groups, size))
        for i, block in enumerate(self.blocks, 1):
            x = block(x, batch.edge_index)
            if separate:
                score = score + self.heads[(i+1) % 5](self.pool(x, groups, size))
        if not separate:
            last = self.pool(x, groups, size)
            if last.ndim == 3:
                last = last.mean(0)
            score = self.heads[0](last)
            for head in self.heads[1:]:
                score = score + head(last)
        return (score.mean(0) if score.ndim == 3 else score)/self.scale


def build(job, cfg):
    require(cfg == job.config(), "参数未锁定")
    model = backbone(job, cfg)
    if job.family == "gin":
        if job.tag != "GRa":
            model.register_forward_hook(temperature)
        sites = 8
    else:
        mode = job.tag[1]
        if mode != "O":
            model = LayerHeads(model, mode)
        sites = 6 if mode == "O" else 4
    steps = [x for x in model.modules() if isinstance(x, Steps)]
    grid = [x for x in model.modules() if isinstance(x, Static)]
    drops = [x for x in model.modules() if isinstance(x, nn.Dropout)]
    require(len(steps) == (sites if job.steps else 0) and all(
        x.steps == 8 and x.node.v_threshold == 4 and x.node.v_reset is None
        and not x.node.detach_reset and x.node.surrogate_function.alpha == 2 for x in steps),
        "IF 定义不符")
    require(len(grid) == (sites if job.kind == "grid" else 0) and
            all(x.variant == "grid" and x.threshold == 4 for x in grid), "九档定义不符")
    require(len(drops) == (4 if job.percent else 0) and all(
        type(m) is BranchDropout and m.p == job.percent/100 for m in drops), "分支屏蔽不符")
    return model


def initial(seed):
    """核对所有同名主体参数和对应头。先创建完整原模型，替换头不会改变主体初值。"""
    shared, out = {}, {}
    for tag in TAGS:
        job = Job(tag, seed)
        seed_all(seed)
        model = build(job, job.config())
        for name, p in model.named_parameters():
            ref = shared.setdefault((job.family, name), p.detach().clone())
            require(torch.equal(ref, p), "初始值不同 "+tag+name)
        count, sha = parameters(model)
        out[job.key] = dict(parameters=count, init=sha)
    return out
