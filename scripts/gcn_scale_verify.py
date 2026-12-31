"""04m 从封存位图用第二种算法复核配对、区间、保护与六项判断。无需模型。"""
from itertools import product
from math import sqrt
from pathlib import Path

import numpy as np
from scipy.special import stdtrit

from direct_export import read
from gin_noise import require
from gin_noise_sources import lf

OLD = Path("results/gin-dose/records")
STEMS = {"a0": "a-l4w1-p00", "c0": "a-l4w0-p00", "s0": "s-l4w0-p00",
         "a20": "a-l4w1-p20", "s10": "s-l4w0-p10"}
IF = ("st0", "st10", "st20")
EXTRA = ("at20", "ai20", "ct20")
PRIMARY = ("st0 a20", "st0 s0", "st0 st10", "st0 st20", "st10 a20", "st20 a20")
PAIRS = PRIMARY + tuple(f"{a} {b}" for a in IF for b in EXTRA) + ("st10 s10", "st0 qt0", "st20 st10")
SEEDS = range(911, 919)
ALPHA = .05/6


def close(x, y):
    np.testing.assert_allclose(x, y, atol=2e-10, rtol=0)


def from_files(root, report):
    """不复用配方选择表或 unpackbits，直接按小端位序解码每张图。"""
    require(lf(root/"seal.json") == report["seal"] and lf(OLD/"seal.json") == report["previous_seal"]
            and report["seeds"] == list(SEEDS), "两份封存或编号异常")
    matrices, counts = {}, {}
    for name in (*STEMS, *IF, *EXTRA, "qt0"):
        directory = OLD if name in STEMS else root
        hashes = read(directory/"seal.json")["files"]
        rows, boxes = [], []
        prefix = STEMS[name] if name in STEMS else "scale-"+name
        for seed in SEEDS:
            key = f"gcn-{prefix}-s{seed}"
            files = [f"{part}/{key}.json" for part in ("reload", "holdout")]
            require(all(lf(directory/p) == hashes[p] for p in files), "记录指纹变化")
            r, h = (read(directory/p) for p in files)
            require(all(r[k] == h[k] for k in ("weights", "epoch", "key", "training", "card"))
                    and r["key"] == key and h["card"] == (seed-1) % 2, "对应关系错位")
            raw = bytes.fromhex(h["bitmap"])
            require(len(raw) == 625, "位图不是 5000 张")
            row = [(b >> j) & 1 for b in raw for j in range(8)]
            require(sum(row) == h["correct"], "位图与计数不符")
            rows.append(row)
            boxes.append([r["train"], r["val"], sum(row)])
        matrices[name] = np.asarray(rows, dtype=np.int8)
        counts[name] = np.asarray(boxes, dtype=np.int64)
        table = report["groups"][name]
        for k, v in zip(("t", "v", "h"), (counts[name]/[400, 50, 50]).T, strict=True):
            close(table[k], v)
            close(table[k+"_mean"], sum(v)/8)
        close(table["h_sd"], np.std(table["h"], ddof=1))
    return matrices, counts


def cross(sample, seed, draws):
    """逐次取出被抽到的行后求和，避免用主计算的权重矩阵乘法。"""
    random = np.random.default_rng(seed)
    sums = []
    for start in range(0, draws, 128):
        n = min(128, draws-start)
        r = random.integers(8, size=(n, 8))
        g = random.integers(5000, size=(n, 5000), dtype=np.int32)
        reselected = sample[r].sum(axis=1, dtype=np.int16)
        sums.extend(reselected[np.arange(n)[:, None], g].sum(axis=1).tolist())
    return np.sort(np.asarray(sums, dtype=float)/400)


def quantile(sorted_values, p):
    pos = p*(len(sorted_values)-1)
    left = int(pos)
    return sorted_values[left] + (pos-left)*(sorted_values[left+1]-sorted_values[left])


def welch(left, right, alpha, widen):
    # 以每份图数为单位计算标准误。每组 ±1 张的样本标准差改变量至多 sqrt(8/7)。
    sd = np.std([left, right], axis=1, ddof=1)
    radius = sqrt(8/7) if widen else 0.
    u = np.maximum(0., sd-radius)**2
    v = (sd+radius)**2
    if not sum(v):
        return 0.
    df = min(7*(a+b)**2/(a*a+b*b) for a, b in product(*zip(u, v)) if a+b)
    return -stdtrit(df, alpha/2) * sqrt(sum(v)/8)/50


def impaired(counts, widen):
    out = {}
    for name in (*IF, *EXTRA, "s10", "a20", "qt0"):
        ref = "a0" if name.startswith("a") else "c0" if name.startswith("c") else "s0"
        train, val, held = (counts[ref]-counts[name]).sum(axis=0)
        reasons = []
        if val >= 400:
            reasons.append("v")
        if held >= 400-16*int(widen):
            reasons.append("h")
        if train >= 16000 and reasons:
            out[name] = reasons
    return out


def decide(delta, margin, limits, blocked):
    if not blocked:
        if delta-margin >= 1 and all(l > 0 for l, _ in limits):
            return "左侧领先"
        if delta+margin <= -1 and all(h < 0 for _, h in limits):
            return "右侧领先"
        if all(-1 < l <= h < 1 for l, h in limits):
            return "实用相当"
    return "未定"


def verify(report, matrices, counts, draws=50000):
    flags = [impaired(counts, w) for w in (False, True)]
    require(report["impaired"] == flags[0] and report["impaired_sensitive"] == flags[1],
            "失训规则复核未过")
    verdicts = []
    for i, (pair, row) in enumerate(zip(PAIRS, report["tests"], strict=True)):
        a, b = pair.split()
        require(row["labels"] == [a, b] and row["seed"] == 44001+i and row["draws"] == draws,
                "比较对象或随机流变化")
        left, right = counts[a][:, 2], counts[b][:, 2]
        delta = int(sum(left-right))/400
        close(delta, row["delta"])
        close((left-right)/50, row["paired_delta"])
        sample = cross(matrices[a]-matrices[b], 44001+i, draws)
        levels = [("nominal", .05)] + ([("adjusted", ALPHA)] if i < 15 else [])
        for label, alpha in levels:
            half = welch(left, right, alpha, False)
            w = [delta-half, delta+half]
            ci = [quantile(sample, p) for p in (alpha/2, 1-alpha/2)]
            close(w, row["welch"][label])
            close(ci, row["crossed"][label])
        if i >= 15:
            require(row["phase"] == "descriptive" and "verdict" not in row, "描述项被判胜负")
            continue
        lo, hi = (int(sum(left-right))+np.array([-16, 16]))/400
        half = welch(left, right, ALPHA, True)
        w1 = [lo-half, hi+half]
        ci1 = [ci[0]-.04, ci[1]+.04]
        safe = row["sensitivity"]
        for k, expected in (("points", [lo, hi]), ("welch", w1), ("crossed", ci1)):
            close(expected, safe[k])
        raw = decide(delta, 0, (w, ci), a in flags[0] or b in flags[0])
        protected = decide(delta, .04, (w1, ci1), a in flags[1] or b in flags[1])
        result = raw if raw == protected else "未定"
        require((row["raw"], safe["verdict"], row["verdict"]) == (raw, protected, result),
                pair+" 保护前后判决不符")
        verdicts.append(result)
    wins = {p for p, v in zip(PAIRS[:15], verdicts, strict=True) if v == "左侧领先"}
    for key in IF:
        expected = dict(first=verdicts[PRIMARY.index(key+" a20")], second_open=key+" a20" in wins,
                        impaired=key in flags[1], all_four=all(key+" "+r in wins for r in ("a20", *EXTRA)))
        require(report["gates"][key] == expected, "四项合取复核不符")
    require(report["zero_beats_both"] == ({"st0 st10", "st0 st20"} <= wins), "零档结论不符")
