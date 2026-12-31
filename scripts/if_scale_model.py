"""04n 第二部分。元数据、模型、等效读出坐标和固定顺序。"""
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn
from spikingjelly.activation_based import surrogate

from gin_dose import build as standard, for_card
from gin_learn import optimizer as original, parameters
from gin_mechanism import BranchDropout
from gin_noise import require
from gin_study import Params
from gnn2snn.direct_train.network import Steps
from gnn2snn.teachers.state import seed_all
from if_scale_data import Probe, head_keys, readouts

LOCK = "8033b6ce18f1d30a04a3e44d28e03d5701fb0bc8"
PLAN = Path("tasks/04n-if-output-training.md")
PLAN_SHA = "e28e470ad01397b96a09b8086ade7f1ad9591df45b54a93a90a2aef4e3c275fe"
PROBE = "a71e45fbfc142210c23846e0efa792e17c8dc2e5"
PROBE_RESULT = "7a1045d374400f4f71ae3abc17855b83c8043f014eaf4616f6313dbc4335fbe2"
SPLIT_SHA = "086c555e2da36ece005b2315d7daad33d8180704addea5e32f2f188e43fc8ea5"
REPORT = Path("results/if-scale")
SEEDS = tuple(range(1011, 1019))
TAGS = ("gcn-A", "gin-A", "gcn-B", "gin-B", "gcn-X2", "gcn-X8",
        "gcn-P", "gcn-P2", "gcn-P8", "gcn-C", "gcn-I", "gin-I", "gcn-R", "gin-R", "gcn-G")


@dataclass(frozen=True)
class Run:
    tag: str
    seed: int
    stage = "confirm"

    def __post_init__(self):
        require(self.tag in TAGS and type(self.seed) is int and self.seed in SEEDS, "未登记的配置")

    @property
    def key(self):
        return f"response-{self.tag}-s{self.seed}"

    @property
    def family(self):
        return self.tag.split("-")[0]

    @property
    def arm(self):
        return self.tag.split("-")[1]

    @property
    def kind(self):
        return "a" if self.arm in ("P", "P2", "P8", "C") else "s"

    @property
    def steps(self):
        return 8 if self.kind == "s" else 0

    @property
    def percent(self):
        return 20 if self.arm.startswith("P") else 0

    @property
    def d(self):
        return {"R": 100., "B": 100., "X2": .5, "X8": .125, "P2": .5, "P8": .125}.get(self.arm, 1.)

    @property
    def params(self):
        return Params(4., 1.e-4 if self.percent else 0., self.percent/100,
                      4. if self.steps else None)

    @property
    def config_path(self):
        return Path("configs/cifar10-sp")/(self.family+".json")

    def config(self):
        return replace(Probe(self.family, self.kind, 1001).config(), decay=self.params.decay)

    def description(self):
        return dict(d=self.d, init={"I": .01, "R": 100.}.get(self.arm, 1.),
                    readout_decay=self.params.decay/self.d**2, steps=self.steps,
                    output_alpha=(.5 if self.arm == "G" else 2.) if self.steps else None)


def jobs(with_g):
    require(type(with_g) is bool, "缺少 G 准入决定")
    return [Run(k, s) for k in (TAGS if with_g else TAGS[:-1]) for s in SEEDS]


def waves(card, with_g):
    return [for_card([Run(tag, s) for s in SEEDS], card) for tag in (TAGS if with_g else TAGS[:-1])]


def build(job, cfg):
    require(isinstance(job, Run) and cfg == job.config(), "模型与任务不符")
    model = standard(job, cfg)
    require(all(type(model.get_submodule(x)) is nn.Linear for x in readouts(job.family)),
            "读出变化")
    spikes = {n: m for n, m in model.named_modules() if isinstance(m, Steps)}
    require(len(spikes) == ({"gin": 8, "gcn": 6}[job.family] if job.steps else 0)
            and all(m.steps == 8 and m.node.v_threshold == 4. and m.node.v_reset is None
                    and not m.node.detach_reset and type(m.node.surrogate_function) is surrogate.ATan
                    and m.node.surrogate_function.alpha == 2. for m in spikes.values()), "IF 变化")
    drops = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    require(len(drops) == (4 if job.percent else 0) and all(
        type(m) is BranchDropout and m.p == .2 and m is model.blocks[i].relu[1]
        for i, m in enumerate(drops)), "普通版分支屏蔽变化")
    if job.arm == "G":
        for name in ("head.1", "head.3"):
            spikes[name].node.surrogate_function = surrogate.ATan(alpha=.5)
    if job.arm in ("I", "R"):
        with torch.no_grad():
            for name in head_keys(job.family):
                p = model.get_parameter(name)
                if job.arm == "I":
                    p.div_(100.)
                else:
                    p.mul_(100.)
    if job.d != 1.:
        model.register_forward_hook(lambda module, args, result: result/job.d)
    return model


def optimizer(model, cfg, job):
    if job.arm not in ("P2", "P8"):
        return original(model, cfg)
    names = head_keys(job.family)
    body = [p for n, p in model.named_parameters() if n not in names]
    head = [p for n, p in model.named_parameters() if n in names]
    require(len(head) == 2 and cfg.weight_decay == 1.e-4, "普通版匹配组错误")
    opt = torch.optim.Adam([dict(params=body, weight_decay=cfg.weight_decay),
                            dict(params=head, weight_decay=cfg.weight_decay/job.d**2)], lr=cfg.lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=.5, patience=10)
    return opt, scheduler


def initial(with_g):
    """同编号同架构，除预定的 I、R 外，所有参数逐元素相同。"""
    anchors, hashes = {}, {}
    for job in jobs(with_g):
        seed_all(job.seed)
        model = build(job, job.config())
        ref = anchors.setdefault((job.family, job.seed), dict(model.named_parameters()))
        require(ref.keys() == dict(model.named_parameters()).keys(), "参数名变化")
        with torch.no_grad():
            for name, p in model.named_parameters():
                expected = ref[name]
                if name in head_keys(job.family):
                    if job.arm == "I":
                        expected = expected/100.
                    elif job.arm == "R":
                        expected = expected*100.
                require(torch.equal(p, expected), "初值错误 "+job.key+" "+name)
        hashes[job.key] = parameters(model)[1]
    return hashes
