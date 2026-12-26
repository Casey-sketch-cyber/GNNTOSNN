"""04g 的四项预设对照，和 04f 共用区间与数值敏感性计算。"""
from gin_mech_stats import DRAWS, contrast_test

S = ("snorm", "s")
A = ("anorm", "a")
TESTS = (
    ("gain", "plus", {"snorm": 1, "s": -1}, None, (S,)),
    ("interaction", "plus", {"snorm": 1, "s": -1, "anorm": -1, "a": 1}, S, (S, A)),
    ("original", "plus", {"snorm": 1, "a": -1}, None, (S,)),
    ("matched", "plus", {"snorm": 1, "anorm": -1}, None, (S, A)),
)
CUTS = (1.448, 1.448, 1., 1.)
TAILS = {"nominal": .025, "adjusted": .025/len(TESTS)}


def decide(effect, gain, cut, intervals, impaired):
    if impaired:
        return "unclear"
    if (effect >= cut and (gain is None or gain >= cut)
            and all(lo > 0 for lo, hi in intervals)):
        return "supported"
    if all(hi < 0 for lo, hi in intervals):
        return "behind"
    if all(hi < cut for lo, hi in intervals):
        return "below"
    return "unclear"


def agreement(verdicts):
    values = set(verdicts)
    if len(values) == 1:
        return next(iter(values))
    if values == {"behind", "below"}:
        return "below"
    return "unclear"


def overall(tests):
    if [t["key"] for t in tests] != [row[0] for row in TESTS]:
        raise ValueError("迁移比较缺失或顺序不符")
    wins = {t["verdict"] for t in tests[2:]}
    if wins == {"supported"}:
        return "both"
    if wins & {"below", "behind"}:
        return "excluded"
    return "unclear"


def calculate(hits, trains, official, envelope, *, draws=DRAWS):
    tests = []
    for i, (spec, cut) in enumerate(zip(TESTS, CUTS, strict=True), 1):
        # 第 3、4 项也必须检查各自新增侧相对原侧是否失训，即使原侧不在该差值中。
        # 为此把仅供检查的锚点显式列入，系数为零，不参与对比或区间宽度。
        key, family, weights, gain, checks = spec
        all_keys = dict(weights)
        for pair in checks:
            for alias in pair:
                all_keys.setdefault(alias, 0)
        full = key, family, all_keys, gain, checks
        test = contrast_test(i, full, hits, trains, draws=draws, official=official,
                             envelope=envelope, cut=cut, tails=TAILS, seed=40500+i, policy=decide)
        test["weights"] = weights
        test["verdict"] = agreement([test["initial_verdict"],
                                     *(r["verdict"] for r in test["sensitivity"].values())])
        tests.append(test)
    return tests
