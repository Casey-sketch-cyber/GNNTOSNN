"""04k 标准 GIN 固定的六个新变体。"""
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from spikingjelly.activation_based import surrogate

from gin_dose import CONFIRM, Dose
from gin_dose import build as original
from gin_learn import parameters
from gin_mechanism import temperature
from gin_noise import require
from gin_recovery import OUTPUT
from gin_study import Params
from gnn2snn.direct_train.network import Steps
from gnn2snn.teachers.state import seed_all

LOCK = "9876e751e9808d2e3a4c2c873ce79cda2574c8f6"
PLAN = Path("tasks/04k-codex-gin-spike-fit.md")
PLAN_SHA = "72aafefaaaa908bc245db22b9f6151bd1ffaf49b8e898346fbb680c9d2059fd9"
PREVIOUS = "ee747cc7a5c67c7126363877c3202624e1623277"
REPORT = Path("results/gin-spike-fit")
J_REPORT = Path("results/gin-dose")
RECOVERY = "d0720971eb3d501730a37ffc8732e03ade74cbf3"
NEW, OLD = "gnntosnn-04k-fit", OUTPUT


@dataclass(frozen=True)
class Recipe:
    tag: str
    kind: str
    percent: int
    lr: float
    decay: float
    output_divisor: int = 100
    init_divisor: int = 1
    alpha: float | None = None


NEW_ARMS = (
    Recipe("at30", "a", 30, .002, 1e-6),
    Recipe("ai30", "a", 30, .002, 1e-4, 1, 100),
    Recipe("ct30", "a", 30, .004, 0.),
    Recipe("qt20", "grid", 20, .004, 0.),
    Recipe("st20", "s", 20, .004, 0., alpha=2.),
    Recipe("gt20", "s", 20, .004, 0., alpha=.5),
)
ARMS = {r.tag: r for r in NEW_ARMS}
PRIOR = {"a0": "gin-A0", "c0": "gin-C0", "a30": "gin-Ap", "s0": "gin-S0",
         "s20": "gin-Sp", "st0": "gin-temp"}


@dataclass(frozen=True)
class Fit:
    recipe: Recipe
    seed: int
    family = "gin"
    stage = "confirm"

    def __post_init__(self):
        require(self.recipe in NEW_ARMS and type(self.seed) is int and self.seed in CONFIRM,
                "04k 未登记的干预或训练编号")

    @property
    def key(self):
        return f"gin-fit-{self.recipe.tag}-s{self.seed}"

    @property
    def config_path(self):
        return Path("configs/cifar10-sp/gin.json")

    @property
    def kind(self):
        return self.recipe.kind

    @property
    def percent(self):
        return self.recipe.percent

    @property
    def steps(self):
        return 8 if self.kind == "s" else 0

    @property
    def params(self):
        return Params(self.recipe.lr/.001, self.recipe.decay, self.percent/100,
                      None if self.kind == "a" else 4.)

    def config(self):
        base = Dose("gin", "a", 2, 1, 30, self.seed).config()
        return replace(base, lr=self.recipe.lr, decay=self.recipe.decay)


def jobs():
    return [Fit(r, s) for r in NEW_ARMS for s in CONFIRM]


def build(job, cfg):
    """复用 04j 的骨架与分支掩码。返回模型后才构造优化器。"""
    require(isinstance(job, Fit) and cfg == job.config(), "04k 配方或配置不符")
    model = original(job, cfg)
    spec = job.recipe
    neurons = [m.node for m in model.modules() if isinstance(m, Steps)]
    require(len(model.heads) == 5 and len(neurons) == (8 if job.steps else 0), "读出头或 IF 数量变动")
    for node in neurons:
        require(node.v_threshold == 4. and node.v_reset is None and not node.detach_reset
                and isinstance(node.surrogate_function, surrogate.ATan)
                and node.surrogate_function.alpha == 2., "原始 IF 配置不符")
        if spec.alpha != 2.:
            node.surrogate_function = surrogate.ATan(alpha=spec.alpha)
    if spec.init_divisor == 100:
        with torch.no_grad():
            for value in model.heads.parameters():
                value.div_(100)
    if spec.output_divisor == 100:
        model.register_forward_hook(temperature)
    return model


def check_initial():
    """用相同随机流重建 A30，逐参数核实新变体并登记初值摘要。"""
    out = {}
    for seed in CONFIRM:
        seed_all(seed)
        ref = Dose("gin", "a", 2, 1, 30, seed)
        base = original(ref, ref.config())
        expected = dict(base.named_parameters())
        require(len([k for k in expected if k.startswith("heads.")]) == 10, "读出权重或偏置不全")
        out[str(seed)] = {"common": parameters(base)[1]}
        for r in NEW_ARMS:
            seed_all(seed)
            item = Fit(r, seed)
            test = build(item, item.config())
            observed = dict(test.named_parameters())
            require(expected.keys() == observed.keys(), "可训练参数变化")
            for k, src in expected.items():
                tgt = src / 100 if r.tag == "ai30" and k.startswith("heads.") else src
                require(torch.equal(observed[k], tgt), "初值变化超出登记")
            out[str(seed)][r.tag] = parameters(test)[1]
    return out
