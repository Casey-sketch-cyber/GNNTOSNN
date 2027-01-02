"""04p 预先列出的对照与多层读出两项联合结论。差值单位均为百分点。"""
from __future__ import annotations

import numpy as np

from gin_mech_stats import analytic, extrema, paired_cross, welch_outer
from gin_noise import require
from layer_heads import SEEDS, TAGS

DRAWS = 50_000
MAIN = ("IM IL", "IM IX", "IM IL RM RL", "IM IL ZM ZL")
AUX = (
    "IM IO", "IS IM", "IU IM", "IS IU", "IT IS",
    "IM RM", "IM ZM", "RM ZM", "IS RS", "IS ZS", "RS ZS", "IT RT", "IT ZT", "RT ZT",
    "RM RL", "ZM ZL", "RS RM", "ZS ZM", "RT RS", "ZT ZS",
    "IS ROa", "IS RLa", "IS RMa", "IS RSa", "IS RT",
    "IT ROa", "IT RLa", "IT RMa", "IT RSa",
    "IT GRa", "IT GI", "GI GRa", "GI GZ", "GI GR",
)
# 便于评价末层到整套方案的净变化及缺口，均为描述，不增加主问题。
EXTRA = ("IM RMa", "IM RLa", "IX IL", "IS IL", "IT IL", "IS IO", "IT IO",
         "IM GI", "RM RMa", "RMa RLa", "RSa RMa", "IT IM", "IL RL", "IL ZL",
         "IU IL", "GI IS")
ALL = MAIN + AUX + EXTRA
SIGNS = (1, -1, -1, 1)


def inputs(hits, train):
    require(set(hits) == set(train) == set(TAGS), "缺少预注册配置")
    for k in TAGS:
        require(hits[k].shape == (8, 5000) and np.isin(hits[k], (0, 1)).all()
                and train[k].shape == (8,) and np.issubdtype(train[k].dtype, np.integer)
                and np.all((train[k] >= 0) & (train[k] <= 45000)), "输入范围异常")
    return {k: hits[k].sum(axis=1, dtype=np.int64) for k in TAGS}


def flags(counts, train, drift=0):
    out = {}
    for k in TAGS:
        reasons = []
        if int(train[k].sum()) <= 20*450*8:
            reasons.append("low")
        if not k.startswith("G"):
            reference = k[0]+"L"
            if (int(train[reference].sum()-train[k].sum()) >= 5*450*8 and
                    int(counts[reference].sum()-counts[k].sum())+2*8*drift >= 50*8):
                reasons.append("below_L")
        out[k] = reasons
    return out


def decide(endpoints, welch, crossed, flags):
    if not flags and endpoints[0] >= 1 and min(welch[0], crossed[0]) > 0:
        return "positive"
    if not flags and endpoints[1] <= -1 and max(welch[1], crossed[1]) < 0:
        return "negative"
    return "unclear"


def joint(values):
    return values[0] if values[0] == values[1] else "unclear"


def assess(key, hits, counts, raw_flags, guarded_flags, draws=DRAWS):
    index = ALL.index(key)
    tokens = key.split()
    weights = dict(zip(tokens, SIGNS[:len(tokens)], strict=True))
    require(len(weights) == len(tokens) and len(tokens) in (2, 4)
            and set(weights) <= set(TAGS), "对照未登记")
    v = {k: counts[k] for k in weights}
    tails = {"nominal": .025, "adjusted": .0125 if key in MAIN else .025}
    boot_seed = 48101+index
    values = sum(w*hits[k].astype(np.int16) for k, w in weights.items())
    per_seed = sum(w*v[k] for k, w in weights.items())
    require(np.array_equal(per_seed, values.sum(axis=1)), "差值不一致")
    delta = int(per_seed.sum())/400
    win = [int((per_seed > 0).sum()), int((per_seed == 0).sum()), int((per_seed < 0).sum())]
    welch, paired = analytic(delta, {k: r/50 for k, r in v.items()}, weights, tails)
    crossed = paired_cross(values, boot_seed, draws, tails)
    raw = sorted(k for k in weights if raw_flags[k])
    robust = sorted(k for k in weights if guarded_flags[k])
    bounds = {k: (r-1, r+1) for k, r in v.items()}
    span = extrema(bounds, weights)
    pad = len(tokens)/50
    w = welch_outer(v, bounds, weights, span, tails)
    x = [crossed["adjusted"][0]-pad, crossed["adjusted"][1]+pad]
    original = decide([delta, delta], welch["adjusted"], crossed["adjusted"], raw)
    protected = decide(span, w, x, robust)
    verdict = joint((original, protected)) if key in MAIN else "descriptive"
    return dict(key=key, weights=weights, alpha=2*tails["adjusted"], delta=delta,
                per_seed=(per_seed/50).tolist(), win_tie_loss=win, welch=welch, paired=paired,
                crossed=crossed, seed=boot_seed, draws=draws, flags=raw,
                guarded=dict(delta=span, welch=w, crossed=x, flags=robust),
                original=original if key in MAIN else None, verdict=verdict)


def evaluate(hits, train, draws=DRAWS):
    counts = inputs(hits, train)
    raw, on_edge = flags(counts, train), flags(counts, train, 1)
    arms = {}
    for k in TAGS:
        v, tr = counts[k], train[k]
        arms[k] = dict(validation_counts=v.tolist(), train_counts=tr.tolist(),
                       train=int(tr.sum())/3600, validation=int(v.sum())/400,
                       sd=float(v.std(ddof=1)/50), flag=raw[k], guarded_flag=on_edge[k])
    comparisons = {key: assess(key, hits, counts, raw, on_edge, draws) for key in ALL}
    calls = [comparisons[k]["verdict"] for k in MAIN]
    return dict(seeds=list(SEEDS), draws=draws, arms=arms, comparisons=comparisons,
                multilayer=joint(calls[:2]), interaction=joint(calls[2:]))
