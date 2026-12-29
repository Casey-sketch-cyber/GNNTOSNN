"""V 单独选参、选轮，三份独立复训。原版四格的备选比较只复用 V。"""
from dataclasses import asdict
import hashlib
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from countgin.base import check, digest, fingerprint, need, record
from . import inputs, legacy, models
from .curves import params
from .gate import DATA
from .recipes import REPEATS, SCREEN, recipe, selection


class Optimizer:
    def __init__(self, net, cfg):
        self.net, self.cfg = net, cfg
        self.rate = cfg.rate
        self.steps = 0
        if cfg.author:
            self.optimizer = legacy.LegacyAdam(net)
        else:
            desired = torch.optim.Adam if cfg.step else torch.optim.AdamW
            self.optimizer = desired(net.parameters(), lr=cfg.rate,
                                     weight_decay=0. if cfg.step else 1.e-4,
                                     fused=next(net.parameters()).is_cuda)

    def begin(self, epoch, best):
        self.rate = self.cfg.lr(epoch, best, self.rate)
        if not self.cfg.author:
            for group in self.optimizer.param_groups:
                group["lr"] = self.rate
        self.net.train()

    @torch.no_grad()
    def finite(self):
        # 每轮同时检查权重、BN、梯度和两阶矩，二阶矩溢出不一定会立即污染输出。
        tensors = list(self.net.state_dict().values())
        tensors.extend(p.grad for p in self.net.parameters() if p.grad is not None)
        if self.cfg.author:
            tensors.extend(self.optimizer.m)
            tensors.extend(self.optimizer.v)
        else:
            for state in self.optimizer.state.values():
                tensors.extend((state["exp_avg"], state["exp_avg_sq"]))
        return torch.isfinite(torch.cat([t.reshape(-1) for t in tensors
                                        if t.is_floating_point()])).all()

    def update(self, batch):
        self.net.zero_grad(set_to_none=True)
        out = models.forward(self.net, batch, self.cfg)
        loss = F.cross_entropy(out, batch[-1])
        loss.backward()
        if self.cfg.author:
            need(self.net.eps.grad is None, "旧 GIN-0 的 epsilon")
            self.optimizer.step(self.rate)
        else:
            self.optimizer.step()
        self.steps += 1
        return loss.detach()


@torch.no_grad()
def infer(net, cfg, batches):
    net.eval()
    out = torch.cat([models.forward(net, b, cfg) for b in batches])
    need(bool(torch.isfinite(out).all()), "非有限输出")
    return out


def summarize(logits, labels):
    guesses = logits.argmax(1)
    return (int((guesses == labels).sum()),
            float(F.cross_entropy(logits.double(), labels)),
            fingerprint(guesses.cpu().numpy()))


def write_net(path, key, cfg, seed, avg, best, state, version, selection_hash):
    payload = dict(key=key, recipe=asdict(cfg), seed=seed, avg=avg, best=best, model=state,
                   version=version, selection_hash=selection_hash)
    with path.open("xb") as fp:
        torch.save(payload, fp)
        fp.flush()
        os.fsync(fp.fileno())
    path.chmod(0o400)
    return digest(path)


def reload(cls, path, row, version, key, device):
    blob = torch.load(check(path, row["weights"]), map_location="cpu", weights_only=True)
    cfg = recipe(row["method"], row["cell"])
    need(blob["recipe"] == asdict(cfg) and blob["version"] == version and
         blob["key"] == key and blob["seed"] == row["seed"] and blob["best"] == row["best"]
         and blob["avg"] == row["avg"] and blob["selection_hash"] == row["v_hash"],
         "模型来源与选择记录")
    net = models.build(cls, key, cfg, DATA[key][2], blob["avg"], device)
    net.load_state_dict(blob["model"], strict=True)
    need(params(net) == row["state"], "重新载入的参数和 BN 状态不一致")
    return net, cfg


def trial(cls, key, cfg, seed, source, checkpoints, version, stop, short=None):
    # short 仅给人造图。实图入口只走固定的完整日程。
    train, valid, labels, average = source
    device = train.device
    start = time.monotonic()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    legacy.init_random(seed)
    net = models.build(cls, key, cfg, DATA[key][2], average, device)
    init = params(net)
    optimizer = Optimizer(net, cfg)
    ids = np.arange(train.count, dtype=np.int64)
    picks = hashlib.sha256()
    best, saved, trace = None, None, []
    selected = 0
    for epoch in range(1, (cfg.limit if short is None else short)+1):
        need(not stop.exists(), "排程中断")
        optimizer.begin(epoch, selected)
        losses = []
        for _ in range(cfg.updates if short is None else 2):
            order = legacy.batch_order(ids, cfg.batch)
            need(len(order) == cfg.batch, "训练样本不足")
            picks.update(order.tobytes())
            losses.append(optimizer.update(train.batch(order)))
        need(bool(torch.isfinite(torch.stack(losses)).all() & optimizer.finite()),
             "训练损失、权重、梯度或矩状态非有限")
        hits, ce, code = summarize(infer(net, cfg, valid), labels)
        need(np.isfinite(ce), "验证交叉熵")
        trace.append([hits, ce, optimizer.rate])
        if best is None or (-hits, ce) < best:
            best, selected, v_hash = (-hits, ce), epoch, code
            saved = {k: p.detach().clone() for k, p in net.state_dict().items()}
        if cfg.stop(epoch, selected):
            break
    need(all(bool(torch.isfinite(p).all()) for p in net.state_dict().values())
         and selected and optimizer.steps == epoch*(cfg.updates if short is None else 2),
         "梯度步数或末轮状态")
    net.load_state_dict(saved, strict=True)
    state = params(net)
    path = checkpoints/f"{cfg.model}-{cfg.cell}-{seed}.pt"
    weights = write_net(path, key, cfg, seed, average, selected, saved, version, v_hash)
    cutoff = epoch == cfg.limit and (selected >= 333 if cfg.step else not cfg.stop(epoch, selected))
    params_used = sum(p.numel() for p in net.parameters() if p.grad is not None)
    row = dict(method=cfg.model, cell=cfg.cell, seed=seed, best=selected,
               hits=-best[0], loss=best[1], avg=average, v_hash=v_hash, init=init,
               parameters=params_used, epochs=epoch, steps=optimizer.steps, capped=cutoff,
               file=path.name, weights=weights, state=state, draws=picks.hexdigest())
    restored, _ = reload(cls, path, row, version, key, device)
    # 仅使用重载模型在 T 做训练充分性诊断。V 选轮值保留当轮原记录。
    if seed in REPEATS:
        batches = (train.batch(ids[i:i+64]) for i in range(0, len(ids), 64))
        rows = infer(restored, cfg, batches)
        train_targets = train.y
        correct, ce, _ = summarize(rows, train_targets)
        row.update(train_hits=correct, train_loss=ce)
    row.update(seconds=time.monotonic()-start,
               allocated=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0)
    return row, trace


def sources(t, v, name, device):
    data = {}
    for author in ([False, True] if name == "gin" else [False]):
        cls = inputs.AuthorBank if author else inputs.Bank
        train, validation = cls(t, device), cls(v, device)
        data[author] = (train, inputs.fixed_batches(validation),
                        validation.y, 0. if author else train.avg_log)
    return data


def fit(cls, version, key, name, train, valid, dest, device, stop, short=None):
    dest.mkdir()
    data = sources(train, valid, name, device)
    records = []

    def run(i, seed):
        cfg = recipe(name, i)
        row, trace = trial(cls, key, cfg, seed, data[cfg.author], dest, version, stop, short)
        records.append(dict(row, history=trace))
        note = dest/(row["file"]+".json")
        record(note, records[-1])
        note.chmod(0o400)
        print("trial", name, len(records), round(row["seconds"], 2), flush=True)
        return row

    screen = [run(i, SCREEN) for i in range(8)]
    selected = {name: min(screen, key=selection)["cell"]}
    if name == "gin":
        selected["original"] = min(screen[:4], key=selection)["cell"]
    groups = {i: [run(i, seed) for seed in REPEATS] for i in sorted(set(selected.values()))}
    return dict(rows=records, selected={m: groups[i] for m, i in selected.items()})
