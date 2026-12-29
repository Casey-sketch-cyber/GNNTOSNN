"""与真实曲线无关的选择、取整、并列和失败拦截验收。"""
from copy import deepcopy
from fractions import Fraction
import os

from authorgin.gate import bound, environment, root
from author_summary import cell_score, rounded_tenth, summarize
from author_verify_a import nearest, verify
from countgin.base import need, record


def made_up():
    out = {}
    for key, sizes in (("rb", [200]*10), ("r5", [500]*9+[499])):
        data = []
        for i in range(4):
            rows = []
            for f, n in enumerate(sizes):
                seq = [n//3]*350
                seq[f*10] = n
                seq[172] = seq[200] = n//2+f+(2 if i in (1, 3) else 0)
                rows.append(seq)
            data.append(rows)
        out[key] = dict(fold_sizes=sizes, fold_hits_by_cell=data)
    return out


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise ValueError("错误未被拒绝")


def test():
    x = made_up()
    y = summarize(x)
    out = verify(x, y)
    for k, result in y.items():
        need(result["selected"] == 1 and result["ties"] == [1, 3], "格间次序")
        need(all(r["epoch"] == 173 and r["tied_epochs"] == 2 for r in result["cells"]),
             "误用各折的峰值")
        z = deepcopy(y)
        z[k]["cells"][2]["epoch"] = 201
        reject(lambda: verify(x, z))
        z = deepcopy(y)
        z[k]["cells"][3]["sd_population"] += .001
        reject(lambda: verify(x, z))
    for tenths in range(1000):
        u = Fraction(2*tenths+1, 20)
        want = tenths+tenths % 2
        need(rounded_tenth(u) == rounded_tenth(u*u, True) == want and
             nearest(2*tenths+1, 2) == nearest((2*tenths+1)**2, 4, True) == want,
             "一位小数并列")
    equal = [[467]*350]*10
    _, v = cell_score(equal, [500]*10, 0, (924, 25))
    need(v["close"] and v["mean_delta"] == 1 and v["sd_sample"] == 0, "含边界")
    _, v = cell_score([[468]*350]*10, [500]*10, 0, (924, 25))
    need(not v["close"], "边界外")
    for h, inside in ((457, True), (456, False)):
        _, v = cell_score([[h]*350]*10, [500]*10, 0, (924, 25))
        need(v["close"] is inside, "负方向边界")
    for scores, flags in (([899, 949]*5, (True, True, False)),
                          ([871, 977]+[924]*8, (True, False, True)),
                          ([875, 925]*5, (False, True, False))):
        _, v = cell_score([[h]*350 for h in scores], [1000]*10, 0, (924, 25))
        need((v["mean_matches"], v["sd_population_matches"], v["sd_sample_matches"]) == flags
             and v["population_matches"] == (flags[0] and flags[1]) and
             v["sample_matches"] == (flags[0] and flags[2]), "均值与离散度分别判断")
    bad = deepcopy(x)
    bad["rb"]["fold_hits_by_cell"][2][3][110] = 201
    reject(lambda: summarize(bad))
    return out


if __name__ == "__main__":
    need(os.environ["CUDA_VISIBLE_DEVICES"] == "" and root().parent.name != "rank", "服务器 CPU")
    version = bound()
    print(record(root()/"reports"/("summary-test-"+version[:10]+".json"), dict(
        commit=version, synthetic=True, tests=test(), negative=True, rounding_ties=1000,
        environment=environment())))
