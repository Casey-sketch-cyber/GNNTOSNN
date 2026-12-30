"""只读训练、验证包；筛选与确认使用互不重叠的随机编号。"""
from __future__ import annotations

import io
import math
import time

import numpy as np
import torch
from torch.nn import functional as F

from .common import (GRID, NEURAL, base_seed, check, count, digest, eligible,
                     read, record, schedule, write)
from .neural import Bank, Net, conf, evaluate, predict


def optimum(curve):
    return min(range(len(curve)), key=lambda j: (-curve[j]["correct"], curve[j]["loss"], j))


def config_choice(task, alg, runs):
    valid = [d for d in runs if eligible(task, alg, d["grid"])]
    return min(valid, key=lambda d: (-d["valid"], d["loss"], d["grid"]))["grid"]


def state_bytes(net, avg, alg, grid, seed):
    data = io.BytesIO()
    torch.save({"avg": avg, "state": net.state_dict(), "alg": alg, "grid": grid,
                "seed": seed}, data)
    return data.getvalue()


def restore(path, receipt, alg, device):
    b = read(path, receipt["model_sha"])
    pack = torch.load(io.BytesIO(b), map_location="cpu", weights_only=True)
    check((pack["alg"], pack["grid"], pack["seed"], pack["avg"]) ==
          (alg, receipt["grid"], receipt["seed"], receipt["avg"]), "state binding")
    net = Net(alg, pack["grid"], pack["avg"])
    net.load_state_dict(pack["state"], strict=True)
    return net.to(device).eval()


def fit_one(alg, grid, seed, train, train_batches, validation, path, budget):
    started = time.monotonic()
    size, interval, limit = budget
    check(train.size % size == 0 and interval % (train.size // size) == 0, "partial epoch")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    net = Net(alg, grid, train.avg).to(train.device)
    rate = .003 if GRID[grid][2] == "A" else .001
    opt = torch.optim.AdamW(net.parameters(), lr=rate, weight_decay=1e-4,
                            fused=train.device.type == "cuda")
    curve = []
    best, logits, best_state = None, None, None
    high, low, stale = -1, math.inf, 0
    reason = "limit"
    valid_size = sum(len(b.y) for b in validation)
    order_hash = []
    for tick in range(1, limit+1):
        net.train()
        costs = []
        for _ in range(interval // (train.size // size)):
            perm = rng.permutation(train.size)
            order_hash.append(digest(perm.astype("<i8").tobytes()))
            for indices in perm.reshape(-1, size):
                batch = train.batch(indices)
                opt.zero_grad(set_to_none=True)
                loss = F.cross_entropy(net(batch), batch.y)
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 5.)
                costs.append(torch.stack((loss.detach(), norm.detach())))
                opt.step()
        summary = torch.stack(costs)
        check(torch.isfinite(summary).all().item(), "loss or gradient nonfinite")
        correct, ce, z = evaluate(net, validation)
        curve.append({"correct": correct, "loss": ce, "rate": rate,
                      "train_ce": float(summary[:, 0].mean()), "max_norm": float(summary[:, 1].max())})
        if best is None or (-correct, ce) < best:
            best = (-correct, ce)
            logits = z.detach().clone()
            best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        stale = 0 if correct > high or ce < low else stale+1
        high, low = max(high, correct), min(low, ce)
        if correct == valid_size and ce < .001:
            curve[-1]["train_check"] = evaluate(net, train_batches)[0]
            if curve[-1]["train_check"] == train.size:
                reason = "saturated"
                break
        if stale >= 15:
            reason = "patience"
            break
        if stale in (6, 12):
            rate *= .5
            opt.param_groups[0]["lr"] = rate
    index = optimum(curve)
    check(best == (-curve[index]["correct"], curve[index]["loss"]), "checkpoint order")
    net.load_state_dict(best_state)
    check(all(torch.isfinite(x).all().item() for x in net.state_dict().values()), "bad state")
    sha = write(path, state_bytes(net, train.avg, alg, grid, seed))
    item = dict(grid=grid, seed=seed, model_sha=sha, avg=train.avg,
                parameters=sum(p.numel() for p in net.parameters()), valid=-best[0],
                loss=best[1], best_tick=index+1, ticks=len(curve), reason=reason,
                updates=interval*len(curve), shuffle_sha=digest("".join(order_hash).encode()))
    restored = restore(path, item, alg, train.device)
    v, _, again = evaluate(restored, validation)
    torch.testing.assert_close(again, logits, atol=1e-5, rtol=1e-4)
    check(v == -best[0] and torch.equal(again.argmax(1), logits.argmax(1)), "reload differs")
    t, t_loss, _ = evaluate(restored, train_batches)
    trace_sha = record(path.with_suffix(".json"), curve)
    item.update(train=t, train_loss=t_loss, curve_sha=trace_sha,
                reload_error=float((again-logits).abs().max()),
                seconds=round(time.monotonic()-started, 5))
    return item


def train_bag(task, bag, alg, tv, dest, device, *, trial_budget=None):
    conf(device)
    check(alg in NEURAL, "model")
    training, validation = tv
    train = Bank(*training, device)
    fixed = train.fixed()
    valid = Bank(*validation, device).fixed()
    seed = base_seed(task, bag)
    budget = schedule(bag) if trial_budget is None else trial_budget
    screen = []
    for i in range(len(GRID)):
        score = fit_one(alg, i, seed, train, fixed, valid, dest/f"s{i}.pt", budget)
        screen.append(score)
        print("screen", i, score["updates"], score["seconds"], flush=True)
    chosen = config_choice(task, alg, screen)
    confirm = []
    for j in range(count(bag)):
        score = fit_one(alg, chosen, seed+j+1, train, fixed, valid, dest/f"c{j}.pt", budget)
        confirm.append(score)
        print("confirm", j, score["updates"], score["seconds"], flush=True)
    return dict(alg=alg, budget=budget, screen=screen, chosen=chosen, confirm=confirm,
                v_size=len(validation[0]), t_size=train.size)


def blind_bag(alg, receipt, folder, parts, device):
    conf(device)
    loaded = [restore(folder/f"c{j}.pt", d, alg, device)
              for j, d in enumerate(receipt["confirm"])]
    outputs = {}
    for part, graphs in parts.items():
        fixed = Bank(graphs, None, device).fixed()
        outputs[part] = {alg: [predict(net, fixed).argmax(1).tolist() for net in loaded]}
    return outputs
