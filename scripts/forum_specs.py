"""05a 固定候选表、编号与可重放的数据包验证。"""
from dataclasses import dataclass
import hashlib
import itertools
import json

import numpy as np

from forum_archive import read, require, sha
from forum_features import FULL_WIDTH, TIME_WIDTH, NODE_NAMES, scaler
from forum_metrics import FIXED, ORDER
from forum_nets import NEURAL
from forum_tree import N

SCREEN = (5101, 5102)
CONFIRM = tuple(range(5111, 5119))
TREE = ("full", "time")
BATCH = 512
PATIENCE = 6
EPOCHS = 40
BOOST = 450
BOOST_WAIT = 40
CPU_THREADS = 4
LANES_PER_CARD = 4
TREE_LANES = 8
NET_GRID = [dict(lr=lr, dropout=p) for lr, p in itertools.product(
    (.0003, .001, .003, .006), (0., .2))]
TREE_GRID = [dict(num_leaves=n, min_data_in_leaf=m, learning_rate=lr, lambda_l2=l)
             for n, m, lr, l in itertools.product((7, 15, 31, 63, 127), (50, 200), (.04, .10), (0., 5.))]
LINEAR_GRID = [dict(C=10.**i) for i in range(-4, 4)]
GRID = {k: (NET_GRID if k in NEURAL else TREE_GRID if k in TREE else
            LINEAR_GRID if k == "logit" else [{}]) for k in ORDER}
SPLITS = ("T.npz", "V.npz", "stats.npz")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False,
                                     separators=(",", ":")).encode("utf8")).hexdigest()


def array_hash(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


@dataclass(frozen=True)
class Trial:
    model: str
    candidate: int
    seed: int

    def __post_init__(self):
        require(self.model in GRID and 0 <= self.candidate < len(GRID[self.model]), "未知任务")
        good = (0,) if self.model in FIXED else SCREEN+CONFIRM
        require(self.seed in good, "未知编号")

    @property
    def key(self):
        return f"{self.model}-{self.candidate:02d}-{self.seed}"

    @property
    def config(self):
        return GRID[self.model][self.candidate]

    @property
    def filename(self):
        ext = "pt" if self.model in NEURAL else "txt" if self.model in TREE else "npy"
        return self.key+"."+ext

    @property
    def lane(self):
        if self.model in FIXED:
            return "fixed"
        if self.model in NEURAL:
            # 同一编号的图、序列、集合均在同一物理卡上；候选均分到卡内的进程。
            if self.seed in SCREEN:
                card = SCREEN.index(self.seed)
                pos = self.candidate % LANES_PER_CARD
            else:
                card = CONFIRM.index(self.seed) % 2
                pos = CONFIRM.index(self.seed)//2
            return f"net{card}-{pos}"
        slot = (2*self.candidate+SCREEN.index(self.seed) if self.seed in SCREEN
                else CONFIRM.index(self.seed)) % TREE_LANES
        return f"tree{slot}"


def trials(choice=None):
    jobs = []
    for model in ORDER:
        if choice is None:
            for candidate in range(len(GRID[model])):
                for seed in ((0,) if model in FIXED else SCREEN):
                    jobs.append(Trial(model, candidate, seed))
        else:
            for seed in ((0,) if model in FIXED else CONFIRM):
                jobs.append(Trial(model, choice[model]["index"], seed))
    require(len(set(j.key for j in jobs)) == len(jobs), "重复任务")
    return jobs


def choose(raw):
    """每项仅用 V AUROC，候选表顺序破平。每个维度单独登记边界。"""
    require(set(raw) == {t.key for t in trials()}, "未收齐全部候选")
    selected = {}
    for model in ORDER:
        values = []
        seeds = (0,) if model in FIXED else SCREEN
        for idx in range(len(GRID[model])):
            vals = [raw[Trial(model, idx, s).key]["val_auc"] for s in seeds]
            require(all(0. <= x <= 1. for x in vals), "概率排序指标越界")
            values.append(sum(vals)/len(vals))
        winner = int(np.argmax(values))
        cfg = GRID[model][winner]
        bounds = {}
        for k, v in cfg.items():
            axis = [o[k] for o in GRID[model]]
            bounds[k] = "min" if v == min(axis) else "max" if v == max(axis) else "inside"
        selected[model] = dict(index=winner, config=cfg, mean_auc=values, edges=bounds)
    return selected


def unpack(p, fingerprint):
    require(p.is_file() and not p.is_symlink() and sha(p) == fingerprint, "输入文件或指纹异常")
    with np.load(p, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def check_tensor(x, n, labels):
    require(set(x) == ({"node", "full", "parent", "y"} if labels else {"node", "full", "parent"}),
            "包内列集异常")
    node, full, parent = x["node"], x["full"], x["parent"]
    require(node.shape == (n, N, len(NODE_NAMES)) and full.shape == (n, FULL_WIDTH)
            and parent.shape == (n, N) and n > 0 and full.dtype == node.dtype == np.float32
            and parent.dtype == np.int16 and np.isfinite(node).all() and np.isfinite(full).all(),
            "张量非法")
    require(np.all(parent[:, 0] == 0) and np.all(parent >= 0)
            and np.all(parent[:, 1:] < np.arange(1, N)) and
            np.array_equal(parent, node[:, :, NODE_NAMES.index("parent")]), "前缀父关系不符")
    if labels:
        require(x["y"].dtype == np.uint8 and x["y"].shape == (n,) and
                np.array_equal(np.unique(x["y"]), [0, 1]), "标签形式异常")


def load_train(folder, source_hash):
    require({p.name for p in folder.iterdir()} == set(SPLITS) | {"train-source.json"}
            and not (folder/"train-source.json").is_symlink()
            and sha(folder/"train-source.json") == source_hash, "训练文件清单改变")
    source = read(folder/"train-source.json")
    train, val, normal = [unpack(folder/f, source["files"][f]) for f in SPLITS]
    for tag, data in zip(("T", "V"), (train, val), strict=True):
        check_tensor(data, source["splits"][tag], True)
    require(set(source["files"]) == set(SPLITS) and set(source["splits"]) == {"T", "V"}
            and set(normal) == {"node_mu", "node_sd", "full_mu", "full_sd", "degree_log"}
            and source["schema"] == dict(nodes=list(NODE_NAMES), time_width=TIME_WIDTH,
                                         full_width=FULL_WIDTH), "字段不一致")
    for k, actual in scaler(train).items():
        require(normal[k].shape == actual.shape and
                np.allclose(normal[k], actual, rtol=1e-10, atol=1e-12), "T 统计量不符")
    k = int(train["y"].sum())
    n = len(train["y"])
    require(n <= 100000 and source["primary"] == ("accuracy" if n <= 5*k <= 4*n else "balanced"),
            "训练数或主指标不符")
    return train, val, normal, source["primary"]
