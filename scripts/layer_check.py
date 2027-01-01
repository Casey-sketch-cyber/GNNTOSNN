"""04p 按位解码与逐对复算。在服务器复查，不读取原始图、标签或权重。"""
from __future__ import annotations

from statistics import stdev

import numpy as np
from scipy.special import stdtrit

from gcn_scale_verify import close, quantile
from gin_noise import require
from readout_verify import resample, width

PRIMARY = ["IM IL", "IM IX", "IM IL RM RL", "IM IL ZM ZL"]


def verify(rows, report):
    names = sorted({v["training"]["job"]["tag"] for v in rows.values()})
    require(len(rows) == 184 and len(names) == 23 and sorted(report["arms"]) == names
            and report["seeds"] == list(range(1211, 1219)), "复核样本不符")
    vals, count, train = {}, {}, {}
    for a in names:
        rec = [rows[f"head-{a}-s{i}"]["reload"] for i in range(1211, 1219)]
        vals[a] = np.array([[int(c) for c in f"{int.from_bytes(bytes.fromhex(r['bitmap']), 'little'):05000b}"[::-1]]
                            for r in rec], dtype=np.int16)
        count[a] = vals[a].sum(1)
        train[a] = sum(r["train"] for r in rec)
        group = report["arms"][a]
        require(count[a].tolist() == group["validation_counts"] == [r["val"] for r in rec]
                and group["train_counts"] == [r["train"] for r in rec], "正确数不符")
        close([int(count[a].sum())/400, train[a]/3600, stdev(map(int, count[a]))/50],
              [group["validation"], group["train"], group["sd"]])

    def blocked(a, extra):
        if train[a] <= 72000:
            return True
        base = a[0]+"L"
        return (a[0] != "G" and train[base]-train[a] >= 18000
                and count[base].sum()-count[a].sum() >= 400-16*extra)

    result = {}
    for expr, v in report["comparisons"].items():
        names = expr.split()
        trans = [vals[a] for a in names]
        diff = trans[0]-trans[1]
        if len(names) == 4:
            diff -= trans[2]-trans[3]
        x = diff.sum(1)
        expected = [sum(int(i > 0) for i in x), sum(int(i == 0) for i in x),
                    sum(int(i < 0) for i in x)]
        require(expected == v["win_tie_loss"] and v["draws"] == report["draws"], "胜负统计错误")
        close(x/50, v["per_seed"])
        mean = int(diff.sum())/400
        close(v["delta"], mean)
        adjusted = .0125 if expr in PRIMARY else .025
        close(2*adjusted, v["alpha"])
        draws = resample(diff, v["seed"], v["draws"])
        values = [count[a] for a in names]
        for label, p in [("nominal", .025), ("adjusted", adjusted)]:
            d = width(values, p, False)
            e = -stdtrit(7, p)*stdev(map(int, x))/(50*8**.5)
            close([mean-d, mean+d], v["welch"][label])
            close([mean-e, mean+e], v["paired"][label])
            close([quantile(draws, p), quantile(draws, 1-p)], v["crossed"][label])
        d = width(values, adjusted, True)
        lower, upper = quantile(draws, adjusted), quantile(draws, 1-adjusted)
        pad = len(names)/50
        guard = v["guarded"]
        close([mean-pad, mean+pad], guard["delta"])
        close([mean-pad-d, mean+pad+d], guard["welch"])
        close([lower-pad, upper+pad], guard["crossed"])
        require(v["flags"] == sorted(k for k in names if blocked(k, 0))
                and guard["flags"] == sorted(k for k in names if blocked(k, 1)), "失训条件不符")
        if expr in PRIMARY:
            outcome = "unclear"
            if not guard["flags"] and int(diff.sum()) >= 400+8*len(names) and min(
                    lower-pad, mean-pad-d) > 0:
                outcome = "positive"
            if not guard["flags"] and int(diff.sum()) <= -400-8*len(names) and max(
                    upper+pad, mean+pad+d) < 0:
                outcome = "negative"
            require(v["verdict"] == outcome, "主检判定不符")
            result[expr] = outcome
        else:
            require(v["verdict"] == "descriptive", "辅助项不可用于通过主检")
    for name, keys in (("multilayer", PRIMARY[:2]), ("interaction", PRIMARY[2:])):
        unique = {result[k] for k in keys}
        require(report[name] == (unique.pop() if len(unique) == 1 else "unclear"),
                "联合判定有误")
    return dict(arms=len(vals), runs=len(rows), comparisons=len(report["comparisons"]),
                repeatedly_scored_graphs=0, independent_indices=True,
                independently_decoded=True, draws=report["draws"], primary=result)
