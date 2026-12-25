"""04g 只把标准 GIN 的节点激活前归一化移入 D15，不调整阈值或分类头。"""
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from gin_audit import TRAIN
from gin_learn import network, parameters, read_row
from gin_mechanism import Case, JointBN, Steps
from gin_study import CONFIRM, RESULTS

PLAN = Path("tasks/04g-codex-gin-transfer.md")
LOCK = "0ae656f3667e78a4c7cf048acc144bd0ab1f5ff2"
REPORT = Path("results/gin-transfer")
ORIGINAL = RESULTS / "fair"


@dataclass(frozen=True)
class Transfer:
    side: str
    seed: int

    family = "plus"
    old = False
    stage = "transfer"

    def __post_init__(self):
        if self.side not in ("a", "s") or self.seed not in CONFIRM["plus"]:
            raise ValueError("未登记的迁移组合")

    @property
    def variant(self):
        return self.side + "norm"

    @property
    def anchor(self):
        return Case(self.family, self.side, self.seed)

    @property
    def base(self):
        return self.anchor.base

    @property
    def steps(self):
        return self.base.steps

    @property
    def key(self):
        return f"plus-{self.variant}-s{self.seed}-T{self.steps}"

    @property
    def params(self):
        return self.base.params

    @property
    def config_path(self):
        return self.base.config_path

    def config(self):
        return self.base.config()


def jobs():
    all_jobs = (Transfer(side, seed) for side in ("a", "s") for seed in CONFIRM["plus"])
    return {c.key: c for c in all_jobs}


def sites():
    # 命名以实际模块为准，第一处不包围 embed 或自身通道。
    loc = {"blocks.0.conv.gate": 60}
    for i in range(5):
        for name, width in (("conv.conv.nn.1", 60), ("act.0", 60), ("ff.1", 120)):
            loc[f"blocks.{i}.{name}"] = width
    return loc


def add_norms(model, job):
    norm = JointBN if job.steps else nn.BatchNorm1d
    kind = Steps if job.steps else nn.ReLU
    if sum(isinstance(m, kind) for m in model.modules()) != 21:
        raise ValueError("强档激活数不符")
    for name, width in sites().items():
        activation = model.get_submodule(name)
        if not isinstance(activation, kind):
            raise ValueError(f"{name} 的激活不符")
        model.set_submodule(name, nn.Sequential(OrderedDict(
            before=norm(width), activation=activation)))
    return model


def reference(job):
    return read_row(ORIGINAL, job.base, TRAIN)


def build(job, cfg):
    if cfg != job.config() or cfg.width != 60 or cfg.batch_size != 16:
        raise ValueError("迁移配方不符")
    model = network(job.base, cfg)
    anchor = reference(job)
    if parameters(model) != (anchor["parameters"], anchor["init"]):
        raise ValueError("共享参数初值与 04e 不符")
    saved = {name: p.detach().clone() for name, p in model.named_parameters()}
    add_norms(model, job)
    now = dict(model.named_parameters())
    extra = {f"{k}.before.{t}" for k in sites() for t in ("weight", "bias")}
    if (set(now) != set(saved) | extra or sum(p.numel() for p in now.values()) != 117850
            or any(not torch.equal(now[k], x) for k, x in saved.items())):
        raise ValueError("迁移改变了原参数或参数数目有误")
    for name in sites():
        norm = model.get_submodule(name).before
        if not (norm.weight.eq(1).all() and norm.bias.eq(0).all()
                and norm.running_mean.eq(0).all() and norm.running_var.eq(1).all()):
            raise ValueError("新增 BN 初值错误")
    return model


def initial(job):
    # 初始化只在 CPU 上进行，不改变训练进程的独立采样器及随机数流。
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(job.seed)
        return parameters(build(job, job.config()))


def check_pair(job, row, *, registered=None):
    base = reference(job)
    # Linux 正式运行逐项重建初值。离线跨平台复核时只核对绑定的初始摘要。
    expected = initial(job) if registered is None else (117850, registered)
    if ((row["parameters"], row["init"]) != expected
            or row["epochs"] != 200 or len(row["shuffle"]) != 200
            or any(row[k] != base[k] for k in ("params", "config", "batch_size", "versions",
                                                "config_sha256", "shuffle", "selection", "warmup"))):
        raise ValueError(f"{job.key} 迁移参数、配方、版本或采样顺序不符")
