"""05b 全部候选与预注册对比，禁止按验证结果增删。"""
from itertools import product

# 末尾 r 代表图级求和（除以公开的尺度），d 表示额外给度数。
FACTOR = tuple(a + d + r for a, d, r in product(("gin", "mean"), ("", "d"), ("", "r")))
NETS = FACTOR + ("linear", "gcn", "sage", "pna", "deepsets", "broadcast", "switch")
TREES = ("size", "degree", "local")
SVM = ("ldp", "wl", "oa")
CLASSIC = TREES+SVM
ALL = NETS+CLASSIC
CANDIDATE = "gind"
STRONG = ("meand", "linear", "gcn", "sage", "pna", "deepsets")+CLASSIC
ABLATED = ("broadcast", "switch")
GRID = tuple(product((.001, .004), (0., .4)))
TREE_GRID = tuple(product((7, 31), (5, 25)))
RBF_GRID = tuple(product((1., 10.), (.25, 1.)))
KERNEL_GRID = (.1, 1., 10., 100.)
SCREEN = 5210
CONFIRM = (5211, 5212, 5213)
WIDTH = 64
BATCH = 96
EPOCHS = 200
PATIENCE = 30
ROUNDS = 400
TREE_WAIT = 45


def architecture(method):
    if method not in NETS:
        raise ValueError(method)
    block = method
    if method in FACTOR:
        block = "gin" if method.startswith("gin") else "mean"
    if method == "switch":
        block = "gin"
    return (block, method not in FACTOR or "d" in method,
            method in FACTOR and method.endswith("r"), method == "switch")
