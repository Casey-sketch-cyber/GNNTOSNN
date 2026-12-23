"""仅 CPU 双精度。直接读参数，按层展开，不调用主实现的选档、积分或模型前向。"""
from collections import defaultdict

import torch

from attribution_reference import affine, gin_explicit, norm
from gnn2snn.convert.receiver_timing import calibrate, simulate
from gnn2snn.metrics import output_error


def replay(currents, threshold, value):
    delta = threshold * value / 8
    remain = threshold * .5 - delta
    pulses = []
    for x in currents:
        remain = remain + (x + delta * .25)
        event = (remain >= threshold).to(torch.int32)
        pulses.append(event)
        remain = torch.where(event.bool(), remain - threshold, remain)
    return torch.stack(pulses)


def search(currents, threshold, name):
    total = currents[0].clone()
    for x in currents[1:]:
        total.add_(x)
    quota = ((total/threshold).clamp(min=0, max=4) + .5).to(torch.int32)
    selected = torch.zeros_like(threshold, dtype=torch.int8)
    best = torch.full_like(threshold, torch.iinfo(torch.int64).max, dtype=torch.int64)
    ticks = torch.arange(1, 5).view(-1, 1, 1)
    for option in (0, -1, 1, -2, 2, -4, 4):
        fired = replay(currents, threshold, option).cumsum(0, dtype=torch.int32)
        deviations = 4*fired - ticks*quota
        if name == "M":
            deviations = deviations.sum(1, keepdim=True)
        price = deviations.square().sum(1)
        # 末误差统一乘以 16，前缀三项取和。
        value = price[3] if name == "R" else price[3]*3 + price[:3].sum(0)
        better = value < best
        selected[better] = option
        best = torch.minimum(value, best)
    return selected


def explicit(w, b, theta, arm, lookup=None):
    if "y" in b or b.x.dtype != torch.double or b.x.device.type != "cpu":
        raise ValueError("只接受无标签 CPU 双精度批")
    def head(h, j):
        pool = h.new_zeros((b.num_graphs, h.shape[1]))
        pool.index_add_(0, b.batch, h)
        return affine(w, f"heads.{j}", pool)

    src, dst = b.edge_index
    hs = [affine(w, "embed", b.x)] * 4
    zs = [head(x, 0) for x in hs]
    table, totals = {}, {}
    for i in range(4):
        prefix = f"blocks.{i}."
        inputs = []
        for x in hs:
            agg = torch.zeros_like(x).index_add_(0, dst, x[src])
            inputs.append(x * (1 + w[prefix+"eps"]) + agg)
        for j in (0, 3):
            key = prefix + "mlp."
            ys = [norm(w, key+str(j+1), affine(w, key+str(j), x)) for x in inputs]
            site = key+str(j+2)
            threshold = theta[site]
            if lookup is not None:
                selected = lookup[site]
            elif arm == "A" or i == j == 0:
                selected = torch.zeros_like(threshold, dtype=torch.int8)
            else:
                selected = search(ys, threshold, arm)
            table[site] = selected
            events = replay(ys, threshold, selected)
            totals[site] = events.sum(0, dtype=torch.int16)
            inputs = list((events * threshold).unbind())
        hs = [x + y for x, y in zip(hs, inputs, strict=True)]
        zs = [z+head(x, i+1) for z, x in zip(zs, hs, strict=True)]
    return torch.stack(zs).mean(0), table, totals


def compare(x, y):
    delta = (x-y).abs()
    if not torch.isfinite(delta).all() or delta.max() > 1e-10:
        raise ValueError("双精度核验超差")
    return float(delta.max())


def compare_spikes(capture, reference):
    positions = 0
    if capture.keys() != reference.keys():
        raise ValueError("层次不符")
    for k, totals in reference.items():
        n = torch.stack(capture[k]["events"]).sum(0, dtype=torch.int16)
        if not torch.equal(n, totals):
            raise ValueError(f"{k} 发放次数不同")
        positions += n.numel()
    return positions


@torch.no_grad()
def verify(model, cal, batches, theta):
    """核对逐位置次数、平移、逐图各类分数和 E。绝不计算类别名次。"""
    w = model.state_dict()
    if "y" in cal or any("y" in b for b in batches):
        raise ValueError("双精度检查不使用标签")
    plans, _ = calibrate(model, cal, theta)
    teacher = gin_explicit(w, cal)[0]
    actual_refs = torch.cat([model(b) for b in batches])
    references = torch.cat([gin_explicit(w, b)[0] for b in batches])
    result = {"teacher_max": max(compare(model(cal), teacher), compare(actual_refs, references))}
    result["arms"] = {}
    for a in ("A", "M", "R", "J"):
        codes = plans[a]["codes"]
        ref, table, totals = explicit(w, cal, theta, a)
        if table.keys() != codes.keys() or any(not torch.equal(v, table[k]) for k, v in codes.items()):
            raise ValueError("双精度选档不一致")
        z, capture = simulate(model, cal, theta, a, codes, capture=True)
        n = compare_spikes(capture, totals)
        cal_max = compare(z, ref)
        off = (teacher-ref).sum(0)/len(teacher)
        offset_max = compare(plans[a]["offset"], off)
        del capture, totals
        seq, count = defaultdict(list), 0
        for b in batches:
            original, _, layer_counts = explicit(w, b, theta, a, table)
            z, capture = simulate(model, b, theta, a, codes, capture=True)
            count += compare_spikes(capture, layer_counts)
            seq["actual"].append(z + plans[a]["offset"])
            seq["independent"].append(original + off)
            del capture, layer_counts
        pred, independent = torch.cat(seq["actual"]), torch.cat(seq["independent"])
        err = output_error(actual_refs, pred)
        ref_err = float((independent-references).square().sum() / references.square().sum())
        pred_max = compare(pred, independent)
        if not (abs(err-ref_err) <= 1e-10):
            raise ValueError("双精度 E 不符")
        result["arms"][a] = dict(equal_codes=True, equal_counts=True, cal_positions=n,
                                 positions=count, cal_max=cal_max, offset_max=offset_max,
                                 output_max=pred_max, error=err, independent_error=ref_err,
                                 error_diff=abs(err-ref_err))
    return plans, result
