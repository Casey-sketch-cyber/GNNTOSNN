"""只用校准图选 q。所有验证批次拼接后统一计算指标。"""
from collections import defaultdict
import torch
from gnn2snn.convert.diagnosis import (QS, approx, bias, quantiles, resolve, simulate, trace)
from gnn2snn.metrics import output_error
from gnn2snn.stage1 import degree, limits, groups


def calibrate(net, b, c, ids, steps, e1, parts):
    assert "y" not in b
    ref, activations = trace(net, b)
    bounds = limits(degree(b))
    labels = groups(b, bounds, c, "train", ids)
    tables, chosen, shifts = {}, {}, {}
    if e1:
        labels["copy"] = None
        shifts["negative", 0] = bias(ref, trace(net, b, True)[0])
    for method, group in labels.items():
        tables[method] = (tables["channel"] if method == "copy"
                          else quantiles(activations, group))
        best = {}
        for q in QS:
            ticks = [t for t in steps if method in ("channel", "copy")
                     or chosen["channel", t] == q]
            if not ticks:
                continue
            theta = resolve(tables[method][q], group)
            for t, out in simulate(net, b, theta, ticks, method == "copy").items():
                shift = bias(ref, out)
                err = output_error(ref, out + shift)
                if t not in best or err <= best[t]:
                    best[t] = err
                    chosen[method, t] = q
                    shifts[method, t] = shift
    if parts:
        for t in steps:
            theta = tables["channel"][chosen["channel", t]]
            shifts["clip", t] = bias(ref, approx(net, b, theta))
            shifts["round", t] = bias(ref, approx(net, b, theta, t))
    return bounds, tables, chosen, shifts


def accumulate(stats, d, values, captured):
    for layer, x in captured.items():
        a = values[layer]
        delta = x - a
        terms = torch.stack([delta.square().sum(1), a.square().sum(1), delta.sum(1),
                             a.sum(1), torch.ones_like(d), torch.full_like(d, a.size(1))], 1)
        for name in (layer, "all"):
            if name not in stats:
                stats[name] = terms.new_zeros(256, 6, dtype=torch.double)
            stats[name].index_add_(0, d, terms.double())


def degree_summary(stats, layers):
    result = {}
    for name, matrix in stats.items():
        rows = {}
        for i, (err, energy, diff, act, nodes, n) in enumerate(matrix.tolist()):
            if nodes:
                rows[i] = [err / energy if energy else None, diff / act if act else None,
                           nodes / layers if name == "all" else nodes, act / n]
        result[name] = rows
    return result


def evaluate(net, batches, split, c, plan):
    bounds, tables, chosen, shifts = plan
    scores, stats = defaultdict(list), defaultdict(dict)
    for ids, b in batches:
        ref, values = trace(net, b)
        scores["ref"].append(ref)
        scores["labels"].append(b.y)
        labels = groups(b, bounds, c, split, ids)
        if "copy" in tables:
            labels["copy"] = None
            scores["negative", 0].append(trace(net, b, True)[0] + shifts["negative", 0])
        for method, group in labels.items():
            for q in sorted(set(v for (m, t), v in chosen.items() if m == method)):
                ticks = [t for (m, t), v in chosen.items() if m == method and v == q]
                theta = resolve(tables[method][q], group)
                captured = {} if (4 in ticks and method != "copy" and ("clip", 4) in shifts) else None
                out = simulate(net, b, theta, ticks, method == "copy", captured)
                if captured is not None:
                    accumulate(stats[method], degree(b), values, captured)
                for t in ticks:
                    scores[method, t].append(out[t] + shifts[method, t])
                    if method == "channel" and ("clip", t) in shifts:
                        for k, arg in [("clip", None), ("round", t)]:
                            scores[k, t].append(approx(net, b, theta, arg) + shifts[k, t])
    ref = torch.cat(scores.pop("ref"))
    y = torch.cat(scores.pop("labels"))
    pred = ref.argmax(1)
    acc = 100 * (pred == y).sum().item() / len(y)
    rows, parts = {}, {}
    for (m, t), chunks in scores.items():
        z = torch.cat(chunks)
        p = z.argmax(1)
        a = 100 * (p == y).sum().item() / len(y)
        rows.setdefault(m, {})[t] = dict(q=chosen.get((m, t)), accuracy=a, drop=acc-a,
            agreement=(p == pred).sum().item()/len(y), error=output_error(ref, z))
    if "clip" in rows:
        for t, row in rows["channel"].items():
            first, second = rows["clip"][t]["error"], rows["round"][t]["error"]
            parts[t] = [first, second-first, row["error"]-second]
        del rows["clip"], rows["round"]
    return dict(accuracy=acc, bounds=bounds.tolist(), methods=rows, parts=parts,
                degree={k: degree_summary(v, len(v)-1) for k, v in stats.items()})
