"""04j · 两架构六个剂量的预注册矩阵和选参。选择函数的唯一输入是 V 最高正确数。"""
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from torch import nn

from gin_learn import network
from gin_mechanism import BranchDropout, Static, temperature
from gin_noise import require
from gin_study import Params, StudyConfig
from gnn2snn.config import Config

LOCK = "f788c57e3781c2c8a389ea03bde45fb1145e2bb5"
PLAN = Path("tasks/04j-codex-gin-dose.md")
PLAN_SHA = "a7f036349ba2942a2d52e40a7a2e036e6fa94be2cc27ef6e698c8e3638d5cae8"
PCTS = (0, 10, 20, 30, 40, 50)
FAMILIES = ("gin", "gcn")
BASES = tuple((lr, wd) for lr in (1, 2, 4) for wd in (0, 1))
GIN_A, COMMON = (2, 1), (4, 0)
SEARCH, CONFIRM = (901, 902), tuple(range(911, 919))
REPORT = Path("results/gin-dose")


@dataclass(frozen=True)
class Dose:
    family: str
    kind: str
    lr_milli: int
    l2_1e4: int
    percent: int
    seed: int

    def __post_init__(self):
        base = self.lr_milli, self.l2_1e4
        require(self.family in FAMILIES and self.kind in ("a", "s", "grid", "temp")
                and self.percent in PCTS and self.seed in SEARCH+CONFIRM
                and (base in BASES if self.kind == "a" else base == COMMON)
                and (self.kind in ("a", "s") or self.family == "gin" and self.seed in CONFIRM)
                and (self.kind != "temp" or self.percent == 0), "候选超出预注册范围")

    @property
    def steps(self):
        return 8 if self.kind in ("s", "temp") else 0

    @property
    def params(self):
        return Params(float(self.lr_milli), self.l2_1e4*1e-4, self.percent/100,
                      None if self.kind == "a" else 4.)

    @property
    def config_path(self):
        return Path("configs/cifar10-sp")/(self.family+".json")

    def config(self):
        base = Config.load(self.config_path)
        require(base.lr == .001 and not base.dropout and base.layers == 4
                and base.batch_size == 128 and base.model == self.family, "基础配置变化")
        return StudyConfig(**asdict(replace(base, lr=base.lr*self.params.factor)),
                           decay=self.params.decay, short=False)

    @property
    def stage(self):
        if self.seed in CONFIRM:
            return "confirm"
        return "base" if (self.family, self.kind, self.percent) == ("gcn", "a", 0) else "screen"

    @property
    def key(self):
        return (f"{self.family}-{self.kind}-l{self.lr_milli}w{self.l2_1e4}"
                f"-p{self.percent:02d}-s{self.seed}")


def build(job, cfg):
    require(cfg == job.config(), "模型和训练配方不匹配")
    model = network(job, cfg)
    if job.kind == "grid":
        for name, mod in list(model.named_modules()):
            if isinstance(mod, nn.ReLU):
                model.set_submodule(name, Static("grid", 4.))
    if job.percent:
        for block in model.blocks:
            drop = BranchDropout(job.params.dropout)
            if job.family == "gin":
                block.mlp.append(drop)
            else:
                block.relu = nn.Sequential(block.relu, drop)
    if job.kind == "temp":
        model.register_forward_hook(temperature)
    return model


def base_jobs():
    return [Dose("gcn", "a", *base, 0, s) for base in BASES for s in SEARCH]


def curve(arch, side, gcn_base):
    require(arch in FAMILIES and side in ("a", "s") and tuple(gcn_base) in BASES, "剂量组未登记")
    base = COMMON if side == "s" else GIN_A if arch == "gin" else gcn_base
    return [Dose(arch, side, *base, p, s) for p in PCTS for s in SEARCH]


def screen_jobs(gcn_base):
    return [j for a in FAMILIES for k in ("a", "s") for j in curve(a, k, gcn_base)
            if j.stage == "screen"]


def points(jobs, counts):
    values = [counts[j.key] for j in jobs]
    require(tuple(j.seed for j in jobs) == SEARCH and all(type(x) is int and 0 <= x <= 5000
                                                          for x in values), "V 计分错误")
    return sum(values)


def choose_base(counts):
    return min(BASES, key=lambda b: (-points([Dose("gcn", "a", *b, 0, s) for s in SEARCH],
                                             counts), b))


def selection(counts, include_temp):
    base = choose_base(counts)
    require(type(include_temp) is bool and set(counts) == {
        j.key for j in base_jobs()+screen_jobs(base)}, "筛选项不齐或存在多余记录")
    doses = {}
    for arch in FAMILIES:
        for side in ("a", "s"):
            grid = curve(arch, side, base)
            doses[arch+"-"+side] = min(
                PCTS, key=lambda p: (-points([j for j in grid if j.percent == p], counts), p))
    return dict(gcn=list(base), doses=doses, include_temp=include_temp)


def panel(chosen):
    """保留逻辑表中的别名，执行前以包含所有配置和编号的键精确去重。"""
    out = {}
    for arch in FAMILIES:
        a = GIN_A if arch == "gin" else tuple(chosen["gcn"])
        pa, ps = (chosen["doses"][arch+"-"+side] for side in ("a", "s"))
        groups = [("A0", "a", a, 0), ("C0", "a", COMMON, 0), ("S0", "s", COMMON, 0),
                  ("Ap", "a", a, pa), ("Sp", "s", COMMON, ps)]
        if arch == "gin":
            groups += [("grid", "grid", COMMON, ps)]
            if chosen["include_temp"]:
                groups += [("temp", "temp", COMMON, 0)]
        for label, kind, base, p in groups:
            out[arch+"-"+label] = [Dose(arch, kind, *base, p, s) for s in CONFIRM]
    return out


def confirm_jobs(chosen):
    jobs = [j for group in panel(chosen).values() for j in group]
    unique = list(dict.fromkeys(jobs))
    require(len(unique) == len({j.key for j in jobs}), "训练键冲突")
    return unique


def for_card(jobs, index):
    require(index in (0, 1), "卡号无效")
    return [j for j in jobs if (j.seed - 1) % 2 == index]
