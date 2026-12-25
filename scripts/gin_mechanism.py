"""04f 的预注册矩阵、单项干预和 04e 配对锚点。"""
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from gin_learn import network
from gin_study import CONFIRM, Job, Params, StudyConfig
from gnn2snn.direct_train.network import JointBN, Steps

PLAN = Path("tasks/04f-codex-gin-mechanism.md")
LOCK = "22031dc0b871025d0cac3c31b2bcfc1aab035253"
REPORT = Path("results/gin-mechanism")
INDEX = {"gin-a": 6, "gin-s": 5, "plus-a": 0, "plus-s": 7}
# 键为训练配方的来源，common 等五个单步组也沿用 S 的优化器参数。
CASES = {
    "gin-a": ("ad10", "apost", "atemp", "ainit", "ascale", "acap", "reverse",
              "ad05", "ad20", "astrong"),
    "gin-s": ("sd10", "spost", "stemp", "rate", "common", "scale", "clip", "grid",
              "dead", "sstrong"),
    "plus-a": ("anodrop", "scale", "clip", "grid"),
    "plus-s": ("snodrop", "rate", "head", "gate", "twice", "high"),
}
CROSS = ("astrong", "sstrong")
DOSES = ("ad05", "ad20")
DROPS = {"ad05": .05, "ad10": .10, "ad20": .20, "sd10": .10}
STATIC = {"ascale": "scale", "acap": "clip", "scale": "scale",
          "clip": "clip", "grid": "grid", "dead": "dead"}


class StrongSchedule(StudyConfig):
    """仅交给 04e 训练循环，复用强档批量、优化器、调度、裁剪和停止规则。"""

    @property
    def plus(self):
        return True


@dataclass(frozen=True)
class Case:
    family: str
    variant: str
    seed: int

    def __post_init__(self):
        if self.seed not in CONFIRM.get(self.family, ()) or not self.arm:
            raise ValueError("04f 矩阵外的设置或训练编号")

    @property
    def arm(self):
        for side in ("a", "s"):
            arm = f"{self.family}-{side}"
            if self.variant == side or self.variant in CASES[arm]:
                return arm
        return None

    @property
    def old(self):
        return self.variant in ("a", "s")

    @property
    def base(self):
        return Job(self.arm, INDEX[self.arm], self.seed, 8 if self.arm.endswith("-s") else 0)

    @property
    def steps(self):
        if self.variant in STATIC or self.variant == "common":
            return 0
        return 8 if self.variant == "reverse" else self.base.steps

    @property
    def key(self):
        return f"{self.family}-{self.variant}-s{self.seed}-T{self.steps}"

    @property
    def stage(self):
        return "secondary" if self.variant in CROSS + DOSES else "mechanism"

    @property
    def params(self):
        p = self.base.params
        v = self.variant
        th = 4. if self.family == "gin" or v == "high" else 2.
        if v in CROSS:
            return Params(1., 1e-5, 0., th if self.steps else None)
        prob = 0. if v in ("anodrop", "snodrop") else DROPS.get(v, p.dropout)
        return replace(p, threshold=th if self.steps or v in STATIC else None, dropout=prob)

    @property
    def config_path(self):
        return self.base.config_path

    def architecture(self):
        base = self.base.config()
        if self.variant in CROSS:
            return replace(base, lr=.001, decay=1e-5)
        return replace(base, dropout=self.params.dropout) if base.plus else base

    def config(self):
        cfg = self.architecture()
        return StrongSchedule(**vars(cfg)) if self.variant in CROSS else cfg


def cases():
    return [Case(family, name, seed)
            for family, seeds in CONFIRM.items() for side in ("a", "s")
            for name in (side, *CASES[f"{family}-{side}"]) for seed in seeds]


class Static(nn.Module):
    """逐点单步激活，九档的反向与缩放后截顶完全相同。"""

    def __init__(self, variant, threshold):
        super().__init__()
        self.variant, self.threshold = variant, threshold

    def forward(self, x):
        if self.variant == "dead":
            return ((x - .5).relu() / 3.5).clamp_max(1)
        y = x.relu() / self.threshold
        if self.variant == "scale":
            return y
        c = y.clamp_max(1)
        if self.variant == "clip":
            return c
        if self.variant != "grid":
            raise ValueError("单步激活未登记")
        return c + ((8*c).floor()/8 - c).detach()


class BranchDropout(nn.Dropout):
    def forward(self, x):
        if self.training and x.ndim == 3:
            return x * F.dropout(torch.ones_like(x[0]), self.p, True)
        return super().forward(x)


def after_sum(block, inputs, output):
    return block.residual_bn(output)


def feedback(module, inputs, output):
    return output.mean(dim=0, keepdim=True).expand_as(output)


def double_gate(module, inputs, output):
    return output * 2


def temperature(module, inputs, output):
    return output / 100


def build(case, schedule):
    """保持原模块名称和构造顺序，以便逐参数和初值比较。"""
    if schedule != case.config():
        raise ValueError("训练配方与干预不符")
    model = network(case, case.architecture())
    v = case.variant
    if v in STATIC:
        for name, mod in list(model.named_modules()):
            if isinstance(mod, nn.ReLU):
                model.set_submodule(name, Static(STATIC[v], case.params.threshold))
    if v in DROPS:
        for block in model.blocks:
            block.mlp.append(BranchDropout(case.params.dropout))
    if v in ("apost", "spost"):
        norm = JointBN if case.steps else nn.BatchNorm1d
        for block in model.blocks:
            block.residual_bn = norm(schedule.width, affine=False)
            block.register_forward_hook(after_sum)
    if v in ("atemp", "stemp"):
        model.register_forward_hook(temperature)
    if v == "ainit":
        with torch.no_grad():
            for param in model.heads.parameters():
                param.div_(100)
    if v == "rate":
        for layer in model.modules():
            if isinstance(layer, Steps):
                layer.register_forward_hook(feedback)
    if v == "twice":
        for block in model.blocks:
            block.conv.gate.register_forward_hook(double_gate)
    if v in ("gate", "head"):
        if v == "head":
            model.head[1] = nn.ReLU()
        else:
            for block in model.blocks:
                block.conv.gate = nn.ReLU()
        active = set(model.modules())
        model.memories = [m for m in model.memories if m in active]
    return model
