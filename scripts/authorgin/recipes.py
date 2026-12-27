"""B 的预登记候选、选优顺序和训练时长。"""
from dataclasses import asdict, dataclass
from itertools import product

from countgin.base import need
from .gate import GRID

SCREEN, REPEATS = 5310, (5311, 5312, 5313)
NETS = ("gin", "gcn", "sage", "gat", "pna", "gated", "gt")
CLASSIC = ("wl", "oa", "svm", "tree")
RIVALS = NETS[1:]+CLASSIC
ALL = NETS+("original",)+CLASSIC
CS = (.001, .01, .1, 1., 10., 100., 1000., 10000.)
SCALES = (1/128, 1/32, 1/8, 1/4, 1., 4., 16., 64.)
KERNELS = tuple(product((1, 2, 3, 4), CS))
RBF = tuple(product(("local", "returns"), CS, SCALES))
TREES = tuple(product(("local", "returns"), (7, 31), (5, 25)))
TRAD = {"wl": KERNELS, "oa": KERNELS, "svm": RBF, "tree": TREES}
TREE_LIMIT, TREE_WAIT = 600, 55
SIZES = {"rb": 400, "r5": 500}


@dataclass(frozen=True)
class Recipe:
    model: str
    cell: int
    mode: str
    input: str
    depth: int
    width: int
    read: str
    batch: int
    rate: float
    final_drop: float
    hidden_drop: float = 0.
    residual: bool = False
    learn_eps: bool = False

    @property
    def author(self):
        return self.mode == "upstream"

    @property
    def step(self):
        return self.mode != "modern"

    @property
    def limit(self):
        return 350 if self.step else 300

    @property
    def updates(self):
        return 50 if self.step else 32

    def stop(self, epoch, best):
        return (epoch >= 120 and epoch-best >= 65) if self.step else epoch-best >= 35

    def lr(self, epoch, best, current):
        if self.step:
            return self.rate*.5**((epoch-1)//50)
        # 每 12 个完整停滞轮降一次。改善后只重置计数。
        idle = epoch-1-best
        return max(current*.5, self.rate/32) if idle > 0 and idle % 12 == 0 else current


# 非 GIN 的现代格 1–3。后四格结构输入和读出由所有架构共享。
# (输入, 传播层数, 读出, 初始学习率, 头部 dropout, 隐层 dropout, 残差)
PRIVATE = {
    "gcn":   (("D", 2, "mean", .003, .2, .2, False),
              ("L", 3, "sum", .002, .3, .1, True),
              ("L", 5, "mom", .001, .3, .2, True)),
    "sage":  (("D", 3, "sum", .003, .4, 0., False),
              ("L", 2, "mean", .003, .5, .1, False),
              ("L", 4, "mom", .0015, .25, .1, True)),
    "gat":   (("D", 2, "mean", .003, .4, .2, False),
              ("D", 3, "sum", .002, .35, .1, True),
              ("L", 3, "mom", .001, .5, .2, True)),
    "pna":   (("D", 2, "mom", .002, .3, 0., False),
              ("D", 3, "sum", .001, .4, .1, True),
              ("L", 3, "mean", .002, .2, .1, True)),
    "gated": (("D", 3, "sum", .002, .3, .1, True),
              ("L", 2, "mom", .002, .4, 0., True),
              ("L", 5, "mean", .001, .2, .1, True)),
    "gt":    (("D", 2, "mean", .0015, .2, .1, True),
              ("L", 2, "sum", .001, .3, .15, True),
              ("L", 3, "mom", .0007, .4, .15, True)),
}
SHARED = (("D", 4, "mean", .003, .4, 0., False),
          ("D", 3, "mom", .001, .25, .1, True),
          ("L", 4, "sum", .002, .4, 0., True),
          ("L", 3, "mom", .002, .3, .05, True))
WIDTH = {"gin": 64, "gcn": 64, "sage": 64, "gat": 64, "pna": 48, "gated": 48, "gt": 48}


def recipe(name, i):
    need(name in NETS and i in range(8), "候选")
    width = 64 if i in (1, 4, 7) else WIDTH[name]
    if name == "gin" and i < 4:
        bs, drop = GRID[i]
        return Recipe(name, i, "upstream", "constant", 4, 64, "layers", bs, .01, drop)
    if i == 0:
        return Recipe(name, 0, "step", "D", 4, width, "layers", 64, .01, .5,
                      residual=name in ("gt", "gated"))
    src, d, read, lr, p, h, res = PRIVATE[name][i-1] if i < 4 else SHARED[i-4]
    if name in ("gat", "gt", "gated", "pna") and i >= 4:
        lr *= .5
    return Recipe(name, i, "modern", src, d, width, read, 64, lr, p, h,
                  res or name in ("gt", "gated"), name == "gin" and i == 7)


def ledger():
    return dict(nets={m: [asdict(recipe(m, i)) for i in range(8)] for m in NETS},
                classic=TRAD, screen=SCREEN, repeats=REPEATS)


def selection(row):
    # 整数正确数越大越好，其余三项取小。
    return -row["hits"], row["loss"], row["best"], row["cell"]
