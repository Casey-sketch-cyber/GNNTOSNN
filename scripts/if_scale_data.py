"""04n 首次只读旧 T，后续各阶段使用各自独立的文件。"""
import hashlib
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
from torch import nn

import direct_guard as guard
from batch_packed import equal_inputs
from direct_export import read
from gin_dose import build
from gin_dose_data import checked, subset
from gin_inputs import digest
from gin_noise import require
from gin_study import Params, StudyConfig
from gnn2snn.config import Config
from gnn2snn.direct_train.network import Steps
from gnn2snn.teachers.state import atomic_save, sha256, versions

NEW = "gnntosnn-04n"
OLD = "gnntosnn-04m"
OLD_REG = Path("results/gcn-scale/records/registration.json")
OLD_SHA = "80bb5704f767a0bca67e4249b52109e217f735823290cd2596a8e70b6b4e1170"
LOCK = "740a1827f29ba9c3b79c48946328aae938b42f91"
PLAN = Path("tasks/04n-if-output-probe.md")
PLAN_SHA = "bac0394af17cb58e544f12c792c754675b9b8054a2a4e18f79db017cc2202298"
SPLIT, ORDER = 46027, 46028
SEEDS = tuple(range(1001, 1009))
FAMILIES = ("gin", "gcn")
ANCHOR = {"gin": 100., "gcn": 1.}
GRID = tuple(2.**k for k in range(-8, 5))
AT = (0, 32, 128)


def previous():
    require(sha256(OLD_REG) == OLD_SHA, "04m 登记变化")
    prev = read(OLD_REG)
    require(prev["versions"] == versions(), "原环境变化")
    return prev["data"]["splits"]


def indices(y, per_class=500):
    labels = y.reshape(-1).cpu().numpy()
    require(labels.dtype.kind in "iu" and set(labels.tolist()) == set(range(10)), "训练类别不符")
    rng = np.random.Generator(np.random.PCG64(SPLIT))
    mask = np.zeros(len(labels), dtype=bool)
    for label in range(10):
        ids = np.flatnonzero(labels == label)
        require(len(ids) > per_class > 0, "该类不够留出")
        rng.shuffle(ids)
        mask[ids[:per_class]] = True
    f, u = [torch.from_numpy(np.flatnonzero(m)).long() for m in (~mask, mask)]
    require(len(u) == 10*per_class and torch.equal(torch.cat((f, u)).sort().values,
                                                  torch.arange(len(labels))), "分图错误")
    return f, u


def batches():
    rng = np.random.Generator(np.random.PCG64(ORDER))
    return torch.from_numpy(rng.permutation(35000)[:136*128]).long().reshape(136, 128)


def partition(source, ids, target):
    part = subset(source, ids)
    require(len(part) == len(ids), "图数变化")
    fingerprint = hashlib.sha256()
    for start in range(0, len(ids), 128):
        selected = ids[start:start+128]
        block = part(list(range(start, start+len(selected))))
        equal_inputs(source(selected), block)
        for tensor in (block.x, block.edge_index, block.y, block.batch, block.ptr):
            fingerprint.update(tensor.contiguous().numpy().tobytes())
    atomic_save(vars(part), target)
    rec = dict(count=len(ids), indices=digest(ids), input=fingerprint.hexdigest(),
               file=sha256(target), nodes=len(part.x), edges=part.edge.size(1))
    target.chmod(0 if target.name == "U.pt" else 0o400)
    return rec


def prepare(root):
    old = previous()
    path = guard.personal_dir()/OLD/"data/T.pt"
    require(path.stat().st_mode & 0o777 == 0o400 and old["T"]["count"] == 40000, "T 不符")
    data = checked(path, old["T"])
    dest = root/"data"
    dest.mkdir(mode=0o700, exist_ok=False)
    parts = {name: partition(data, ids, dest/(name+".pt"))
             for name, ids in zip(("F", "U"), indices(data.y), strict=True)}
    require(sha256(path) == old["T"]["file"] and parts["F"]["count"] == 35000, "T 或 F 变化")
    ids = batches()
    return dict(seed=SPLIT, source=old["T"]["file"], splits=parts,
                order=ORDER, warm=digest(ids[:128]), measurement=digest(ids[128:]))


def fit_set(root, rec):
    path = root/"data"
    ids = batches()
    require((path/"U.pt").stat().st_mode & 0o777 == 0
            and rec["seed"] == SPLIT and rec["order"] == ORDER
            and rec["warm"] == digest(ids[:128]) and rec["measurement"] == digest(ids[128:]),
            "U 已开启或排列变化")
    return checked(path/"F.pt", rec["splits"]["F"])


@dataclass(frozen=True)
class Probe:
    family: str
    kind: str
    seed: int
    percent = 0

    def __post_init__(self):
        require(self.family in FAMILIES and self.kind in ("s", "a")
                and self.seed in SEEDS, "探针超出登记")

    @property
    def config_path(self):
        return Path("configs/cifar10-sp")/(self.family+".json")

    @property
    def steps(self):
        return 8 if self.kind == "s" else 0

    @property
    def params(self):
        return Params(4., 0., 0., 4. if self.steps else None)

    def config(self):
        base = Config.load(self.config_path)
        require(base.lr == .001 and not base.dropout and base.layers == 4 and not base.plus
                and base.batch_size == 128 and base.model == self.family and base.classes == 10
                and base.width == {"gin": 110, "gcn": 146}[self.family], "配置变化")
        return StudyConfig(**asdict(replace(base, lr=.004)), decay=0., short=False)


def readouts(family):
    require(family in FAMILIES, "未知架构")
    return tuple(f"heads.{i}" for i in range(5)) if family == "gin" else ("head.4",)


def head_keys(family):
    return {f"{head}.{part}" for head in readouts(family) for part in ("weight", "bias")}


def construct(job):
    model = build(job, job.config())
    require(all(type(model.get_submodule(name)) is nn.Linear for name in readouts(job.family))
            and not any(isinstance(m, nn.Dropout) for m in model.modules()), "读出或屏蔽不符")
    layers = [m for m in model.modules() if isinstance(m, Steps)]
    require(len(layers) == ({"gin": 8, "gcn": 6}[job.family] if job.steps else 0)
            and all(m.steps == 8 and m.node.v_threshold == 4. and m.node.v_reset is None
                    and not m.node.detach_reset and m.node.surrogate_function.alpha == 2.
                    for m in layers), "IF 不符")
    return model
