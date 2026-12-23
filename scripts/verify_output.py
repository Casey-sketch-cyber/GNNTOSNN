"""03f 的无标签双精度逐项核验。此文件只做对照，不参与正式校准。"""
from collections import defaultdict

import torch

import output_reference as other
from attribution_reference import gin_explicit
from gnn2snn.convert.diagnosis import trace
from gnn2snn.convert.output_search import (ARMS, METRICS, SITES, calibrate, materialize, observed,
                                           relative, run)
from receiver_reference import compare, compare_spikes


def match_scores(a, b):
    return compare(torch.tensor([a[k] for k in METRICS], dtype=torch.double),
                   torch.tensor([b[k] for k in METRICS], dtype=torch.double))


def check_trace(left, right, mine, theirs):
    if (mine["choice"] != theirs["choice"] or left["moves"] != right["moves"]
            or len(left["costs"]) != len(right["costs"])):
        raise ValueError("双精度选档、轨迹或步数不符")
    path = [abs(a-b) for a, b in zip(left["costs"], right["costs"], strict=True)]
    if any(not 0 <= v <= 1e-10 for v in path):
        raise ValueError("双精度候选目标超差")
    return dict(trajectory_max=max(path, default=0.), cal_score_max=match_scores(
        left["scores"], right["scores"]), offset_max=compare(mine["offset"], theirs["offset"]))


@torch.no_grad()
def verify(model, cal, batches, base, log=None):
    """两路各自锁定表，再用未参与选择的无标签训练图核对。"""
    if ("y" in cal or not batches or any("y" in b for b in batches)
            or any(b.x.dtype != torch.double or b.x.device.type != "cpu" for b in [cal, *batches])):
        raise ValueError("复核限无标签 CPU 双精度")
    w = model.state_dict()
    plans, steps = calibrate(model, cal, base, log=log)
    independent, layers = other.search(w, cal, base, log=log)
    result = dict(cal=steps, reference=layers, arms={}, graphs=sum(b.num_graphs for b in batches),
                  nodes=sum(b.num_nodes for b in batches))
    actual, teacher = trace(model, cal)
    expected, target = gin_explicit(w, cal)
    teacher_max = max(compare(actual, expected), *(compare(teacher[k], target[k]) for k in SITES))
    del teacher, target
    for arm in ARMS:
        mine, theirs = plans[arm], independent[arm]
        r = check_trace(steps["arms"][arm], layers["arms"][arm], mine, theirs)
        theta, codes = materialize(base, mine["choice"])
        t, lookup = other.decode(base, theirs["choice"])
        if any(not torch.equal(theta[k], t[k]) or not torch.equal(codes[k], lookup[k]) for k in SITES):
            raise ValueError("双精度阈值或时机表不符")
        z, entries = run(model, cal, theta, codes, arm == "A")
        raw, _, totals = other.explicit(w, cal, t, "M", lookup=lookup)
        r.update(cal_max=compare(z, raw), cal_positions=compare_spikes(entries, totals))
        del entries, totals
        seq = defaultdict(list)
        numerator = dict.fromkeys(SITES, 0.)
        denominator = dict.fromkeys(SITES, 0.)
        alt = [(0., 0.) for _ in SITES]
        count = 0
        for b in batches:
            ref, hidden = trace(model, b)
            y, targets = gin_explicit(w, b)
            teacher_max = max(teacher_max, compare(ref, y),
                              *(compare(hidden[k], targets[k]) for k in SITES))
            z, entries = run(model, b, theta, codes, arm == "A")
            raw, _, counts = other.explicit(w, b, t, "M", lookup=lookup)
            count += compare_spikes(entries, counts)
            seq["steps"].append(z+mine["offset"])
            seq["layers"].append(raw+theirs["offset"])
            seq["ref"].append(ref)
            seq["y"].append(y)
            for k, n in observed(entries).items():
                numerator[k] += float((n*(theta[k]/4)-hidden[k]).square().sum())
                denominator[k] += float(hidden[k].square().sum())
            alt = [(x+u, d+v) for (x, d), (u, v) in
                   zip(alt, other.hidden_sums(counts, t, targets), strict=True)]
            del counts, entries, hidden, targets
        p, q, a, y = [torch.cat(seq[k]) for k in ("steps", "layers", "ref", "y")]
        score = dict(E=float(relative(p, a)),
                     cE=float(relative(p-p.mean(1, keepdim=True), a-a.mean(1, keepdim=True))),
                     H=sum(numerator[k]/denominator[k] for k in SITES)/len(SITES))
        independent_score = other.scores(q, y, other.hidden_loss(alt))
        r.update(positions=count, output_max=compare(p, q), scores=score,
                 independent_scores=independent_score, score_max=match_scores(score, independent_score),
                 equal_counts=True, equal_tables=True)
        result["arms"][arm] = r
    result["teacher_max"] = teacher_max
    return plans, result
