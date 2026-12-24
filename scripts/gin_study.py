"""04e 锁定矩阵。公共报告和服务器训练共用，不读取测试信息。"""
from dataclasses import asdict, dataclass, replace
import hashlib
import json
from pathlib import Path

from gnn2snn.config import Config

ARMS = ("gin-a", "gin-s", "plus-a", "plus-s")
SEARCH, RECHECK = 701, 702
SCREENS = {"gin": 12, "plus": 8}
CONFIRM = {"gin": tuple(range(801, 807)), "plus": tuple(range(801, 806))}
EXTRA = "extra"
SWEEP = (4, 16)
PLAN = Path("tasks/04e-codex-gin-fair.md")
ORIGINAL = "42eaf7f901847e85d5f952eaef3855ca089909ba"
RESULTS = Path("results/gin-verify")


def content_hash(value):
    return hashlib.sha256(json.dumps(value, allow_nan=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


@dataclass(frozen=True)
class Params:
    factor: float
    decay: float
    dropout: float
    threshold: float | None


def candidates(arm):
    if arm not in ARMS:
        raise ValueError("未知对照")
    if arm == "gin-a":
        # 编号 0..11 是主比较，12..23 只用于扩大普通版搜索的敏感性检查。
        out = [Params(lr, wd, 0., None) for wd in (0., 1e-4, 1e-3) for lr in (1., .5, 2., 4.)]
        out += [Params(lr, wd, 0., None) for wd in (0., 1e-5, 5e-4)
                for lr in (.75, 1.5, 3., 6.)]
        return out
    if arm == "gin-s":
        return [Params(lr, wd, 0., th) for wd in (0., 1e-4) for lr in (1., 4.)
                for th in (1., 2., 4.)]
    if arm == "plus-a":
        return [Params(lr, wd, p, None) for lr, wd, p in (
            (1., 1e-5, .05), (.5, 1e-5, .05), (2., 1e-5, .05), (1., 1e-5, 0.),
            (1., 1e-5, .1), (1., 1e-4, .05), (.75, 0., .05), (1.5, 1e-5, .1))]
    return [Params(lr, wd, p, th) for lr, wd, p, th in (
        (1., 1e-5, .05, 1.), (.5, 1e-5, .05, 1.), (2., 1e-5, .05, 1.), (1., 1e-5, 0., 1.),
        (1., 1e-5, .1, 1.), (1., 1e-4, .05, 1.), (1., 1e-5, .05, .5), (1., 1e-5, .05, 2.))]


def family(arm):
    if arm not in ARMS:
        raise ValueError("不支持该模型")
    return arm.split("-")[0]


def control(arm):
    return 5 if arm == "gin-s" else 0


@dataclass(frozen=True)
class Job:
    arm: str
    index: int
    seed: int
    steps: int

    def __post_init__(self):
        fam = family(self.arm)
        if not 0 <= self.index < len(candidates(self.arm)):
            raise ValueError("候选编号越界")
        if self.seed not in (SEARCH, RECHECK, *CONFIRM[fam]):
            raise ValueError("种子未登记")
        permitted = {8} if self.arm.endswith("-s") else {0}
        if self.arm.endswith("-s") and self.seed in CONFIRM[fam][:2]:
            permitted.update(SWEEP)
        if self.steps not in permitted:
            raise ValueError("步数未登记")

    @property
    def key(self):
        return f"{self.arm}-{self.index:02d}-s{self.seed}-T{self.steps}"

    @property
    def stage(self):
        return {SEARCH: "search", RECHECK: "finalist"}.get(self.seed, "confirm")

    @property
    def params(self):
        return candidates(self.arm)[self.index]

    @property
    def config_path(self):
        return Path("configs/cifar10-sp") / ("gin_plus.json" if family(self.arm) == "plus" else "gin.json")

    def config(self):
        p = self.params
        base = Config.load(self.config_path)
        return StudyConfig(**asdict(replace(base, lr=base.lr * p.factor, dropout=p.dropout)),
                           decay=p.decay, short=self.stage == "search" and base.plus)


@dataclass(frozen=True)
class StudyConfig(Config):
    decay: float
    short: bool

    @property
    def epochs(self):
        return 50 if self.short else super().epochs

    @property
    def warmup(self):
        return 1 if self.short else super().warmup

    @property
    def weight_decay(self):
        return self.decay


def jobs(arm, indices, seeds, steps=None):
    t = 8 if arm.endswith("-s") else 0
    return [Job(arm, i, seed, t if steps is None else steps) for i in indices for seed in seeds]


def screening(arm, expanded=False):
    if expanded and arm != "gin-a":
        raise ValueError("仅标准普通版有扩展搜索")
    count = len(candidates(arm)) if expanded else SCREENS[family(arm)]
    return jobs(arm, range(count), [SEARCH])


def validation_count(percent):
    count = round(percent * 50)
    if not 0 <= count <= 5000 or abs(percent * 50 - count) > 1e-8:
        raise ValueError("验证分数与五千张图不符")
    return count


def rank(arm, score, expanded=False):
    initial = screening(arm, expanded)
    points = {j.index: validation_count(score(j)) for j in initial}
    return sorted(points, key=lambda i: (-points[i], i))[:2]


def finalists(arm, score, expanded=False):
    return jobs(arm, rank(arm, score, expanded), [RECHECK])


def winner(arm, score, expanded=False):
    final = finalists(arm, score, expanded)
    values = {}
    for job in final:
        points = validation_count(score(job))
        if family(arm) == "gin":
            points += validation_count(score(replace(job, seed=SEARCH)))
        values[job.index] = points
    return min(values, key=lambda i: (-values[i], i))


def panel(arm, selection, sweep):
    seeds = CONFIRM[family(arm)]
    out = {"base": jobs(arm, [control(arm)], seeds),
           "best": jobs(arm, [selection[arm]], seeds)}
    if arm == "gin-a":
        out[EXTRA] = jobs(arm, [selection[EXTRA]], seeds)
    if sweep and arm.endswith("-s"):
        for t in SWEEP:
            out[f"T{t}"] = jobs(arm, [selection[arm]], seeds[:2], t)
    return out


def matrix():
    return {"arms": {a: [asdict(p) for p in candidates(a)] for a in ARMS},
            "control": {a: control(a) for a in ARMS},
            "search": SEARCH, "finalist": RECHECK, "counts": SCREENS,
            "confirm": {k: list(v) for k, v in CONFIRM.items()}, "sweep": list(SWEEP)}
