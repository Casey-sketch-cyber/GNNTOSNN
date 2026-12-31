"""04m 只定义七个新配方。训练、重载与单次评估共用同一构造器。"""
from dataclasses import dataclass, replace
from pathlib import Path

import torch
from torch import nn
from spikingjelly.activation_based import neuron, surrogate

from gin_dose import CONFIRM, Dose, build as original, for_card
from gin_fit import Recipe
from gin_learn import parameters
from gin_mechanism import BranchDropout, Static, temperature
from gin_noise import require
from gin_study import Params
from gnn2snn.direct_train.network import Steps
from gnn2snn.teachers.state import seed_all

BASE = "4644e9f39db913bf25885e2f36a3cfcf33f2d0f4"
LOCK = "ed3631000d9a6ca91d283752f087142e1a85cb0c"
PLAN = Path("tasks/04m-gcn-spike-scale.md")
PLAN_SHA = "fabc0599cdad155766ca0b82357abb528eb46e9674f36f14b81444c3be2ea801"
SEAL = "263b9cdd2fcdc2a4c36ba789e857251c2775b07a019da4a64f3f27aebfe7050a"
NEW = "gnntosnn-04m"
REPORT = Path("results/gcn-scale")
PRIOR = {"a0": "gcn-A0", "c0": "gcn-C0", "s0": "gcn-S0", "a20": "gcn-Ap", "s10": "gcn-Sp"}
RECIPES = (
    Recipe("st0", "s", 0, .004, 0., alpha=2.),
    Recipe("st10", "s", 10, .004, 0., alpha=2.),
    Recipe("st20", "s", 20, .004, 0., alpha=2.),
    Recipe("at20", "a", 20, .004, 1e-6),
    Recipe("ai20", "a", 20, .004, 1e-4, output_divisor=1, init_divisor=100),
    Recipe("ct20", "a", 20, .004, 0.),
    Recipe("qt0", "grid", 0, .004, 0.),
)
ARMS = {r.tag: r for r in RECIPES}
FINAL = {"head.4.weight", "head.4.bias"}


@dataclass(frozen=True)
class Scale:
    recipe: Recipe
    seed: int
    family = "gcn"
    stage = "confirm"
    config_path = Path("configs/cifar10-sp/gcn.json")

    def __post_init__(self):
        require(self.recipe in RECIPES and type(self.seed) is int and self.seed in CONFIRM,
                "04m 配方或编号未登记")

    @property
    def key(self):
        return f"gcn-scale-{self.recipe.tag}-s{self.seed}"

    @property
    def kind(self):
        return self.recipe.kind

    @property
    def steps(self):
        return 8 if self.kind == "s" else 0

    @property
    def percent(self):
        return self.recipe.percent

    @property
    def params(self):
        return Params(self.recipe.lr/.001, self.recipe.decay, self.percent/100,
                      None if self.kind == "a" else 4.)

    def config(self):
        base = Dose(self.family, "a", 4, 1, 20, self.seed).config()
        require(base.width == 146 and base.readout_layers == 3, "GCN 宽度或读出变化")
        return replace(base, lr=self.recipe.lr, decay=self.recipe.decay)


def jobs():
    return [Scale(r, s) for r in RECIPES for s in CONFIRM]


def waves(card):
    return [for_card([Scale(r, s) for s in CONFIRM], card) for r in RECIPES]


def activations(model):
    layers = [b.relu for b in model.blocks] + [model.head[1], model.head[3]]
    return [m[0] if isinstance(m, nn.Sequential) else m for m in layers]


def build(job, cfg):
    require(isinstance(job, Scale) and cfg == job.config(), "04m 模型与配置不符")
    model = original(job, cfg)
    layers = activations(model)
    expected = {"a": nn.ReLU, "s": Steps, "grid": Static}[job.kind]
    require(len(layers) == 6 and len(set(layers)) == 6 and all(type(m) is expected for m in layers)
            and isinstance(model.head[4], nn.Linear) and tuple(model.head[4].weight.shape) == (10, 36),
            "GCN 六处激活或末层不符")
    drops = [m for m in model.modules() if isinstance(m, nn.Dropout)]
    require(len(drops) == (4 if job.percent else 0) and all(
        type(m) is BranchDropout and m is model.blocks[i].relu[1] and m.p == job.percent/100
        for i, m in enumerate(drops)), "分支屏蔽位置或剂量变化")
    for m in layers:
        if job.steps:
            n = m.node
            require(m.steps == 8 and type(n) is neuron.IFNode and n.v_threshold == 4.
                    and n.v_reset is None and not n.detach_reset and n.step_mode == "m"
                    and type(n.surrogate_function) is surrogate.ATan
                    and n.surrogate_function.alpha == job.recipe.alpha == 2., "IF 配置不符")
        elif job.kind == "grid":
            require(m.variant == "grid" and m.threshold == 4., "九档配置不符")
    if job.recipe.init_divisor == 100:
        with torch.no_grad():
            for value in model.head[4].parameters():
                value.div_(100)
    if job.recipe.output_divisor == 100:
        # Direct.forward 已经做过时间平均，最外层只缩放一次。
        model.register_forward_hook(temperature)
    return model


def check_initial():
    out = {}
    for seed in CONFIRM:
        seed_all(seed)
        ref = Dose("gcn", "a", 4, 1, 20, seed)
        base = original(ref, ref.config())
        expected = dict(base.named_parameters())
        require(FINAL <= expected.keys(), "缺失末层")
        out[str(seed)] = {"common": parameters(base)[1]}
        for r in RECIPES:
            seed_all(seed)
            job = Scale(r, seed)
            model = build(job, job.config())
            actual = dict(model.named_parameters())
            require(expected.keys() == actual.keys(), "参数结构变化")
            for k, source in expected.items():
                wanted = source / 100 if r.tag == "ai20" and k in FINAL else source
                require(torch.equal(actual[k], wanted), "初值变化超出登记")
            out[str(seed)][r.tag] = parameters(model)[1]
    return out
