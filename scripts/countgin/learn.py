"""固定网格与单模型拟合。每个配置单独初始化，V 只用于内折筛选和早停。"""
import copy
import hashlib
import os
import random
import time

import numpy as np
import torch
from torch.nn import functional as F

from .base import check, digest, fingerprint, need
from .network import Classifier
from .spec import EPOCHS, GRID, PATIENCE
from .synthetic import setup


def rng_setup(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    setup()


def lookup(state):
    h = hashlib.sha256()
    for name, t in sorted(state.items()):
        h.update(name.encode("utf8"))
        h.update(fingerprint(t.detach().cpu().numpy()).encode("ascii"))
    return h.hexdigest()


def model(key, method, width, cfg, degree_log):
    return Classifier(key, method, width, GRID[cfg][1], degree_log)


def save_net(path, state):
    with path.open("xb") as fp:
        torch.save({k: v.detach().cpu() for k, v in state.items()}, fp)
        fp.flush()
        os.fsync(fp.fileno())
    path.chmod(0o400)
    return digest(path)


def reload_net(path, info, key, bank):
    state = torch.load(check(path, info["hash"]), map_location="cpu", weights_only=True)
    need(lookup(state) == info["weights"], "模型权重指纹")
    net = model(key, info["method"], bank.width, info["config"], info["degree_log"])
    net.load_state_dict(state, strict=True)
    return net.to(bank.dev).eval()


@torch.no_grad()
def forward(net, bank):
    net.eval()
    order = np.random.default_rng(5204).permutation(bank.count)
    out = torch.cat([net(b) for b in bank.batches(order, net.with_d, net.switched)])
    need(out.shape[0] == bank.count and torch.isfinite(out).all().item(), "预测数量或非有限")
    back = torch.from_numpy(np.argsort(order)).to(bank.dev)
    return out.index_select(0, back)


@torch.no_grad()
def performance(scores, truth):
    correct = int((scores.argmax(1) == truth).sum().item())
    loss = float(F.cross_entropy(scores.double(), truth).item())
    need(np.isfinite(loss), "交叉熵非有限")
    return correct, loss


def init_model(key, method, cfg, seed, width, degree_mean):
    rng_setup(seed)
    net = model(key, method, width, cfg, degree_mean)
    return net, lookup(net.state_dict())


def epoch_order(seed, count, epoch):
    return np.random.default_rng([seed, epoch]).permutation(count)


def fit_net(key, method, cfg, seed, train, valid, path, epochs=EPOCHS, patience=PATIENCE):
    start = time.monotonic()
    net, initial = init_model(key, method, cfg, seed, train.width, train.degree_mean)
    net.to(train.dev)
    opt = torch.optim.AdamW(net.parameters(), lr=GRID[cfg][0], weight_decay=1.e-4,
                            fused=str(train.dev).startswith("cuda"))
    past, best, when, hold, chosen = [], None, 0, None, None
    order = hashlib.sha256()
    for ep in range(1, epochs+1):
        net.train()
        idx = epoch_order(seed, train.count, ep)
        order.update(idx.tobytes())
        finite = torch.ones((), device=train.dev, dtype=torch.bool)
        for b in train.batches(idx, net.with_d, net.switched):
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(b), b.target)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            finite &= torch.isfinite(loss) & torch.isfinite(norm)
            opt.step()
        need(finite.item(), "训练损失或梯度非有限")
        scores = forward(net, valid)
        n, ce = performance(scores, valid.targets)
        past.append([n, ce])
        if best is None or (n, -ce) > best:
            best, when = (n, -ce), ep
            hold, chosen = copy.deepcopy(net.state_dict()), scores.detach().clone()
        elif ep-when >= patience:
            break

    info = {"method": method, "config": cfg, "seed": seed, "initial": initial, "val": past,
            "chosen": when, "order": order.hexdigest(), "degree_log": train.degree_mean,
            "parameters": sum(t.numel() for t in net.parameters()), "file": path.name,
            "weights": lookup(hold), "hash": save_net(path, hold)}
    loaded = reload_net(path, info, key, valid)
    reloaded = forward(loaded, valid)
    need(torch.equal(reloaded, chosen), "神经重载分数改变")
    info["reload"] = fingerprint(reloaded.cpu().numpy())
    info["train_correct"], info["train_loss"] = performance(forward(loaded, train), train.targets)
    info["seconds"] = time.monotonic()-start
    return info


def select(trials):
    def score(t):
        n, ce = t["val"][t["chosen"]-1]
        return n, -ce if ce is not None else 0., -t["config"]

    need([t["config"] for t in trials] == [0, 1, 2, 3], "候选不同")
    return max(trials, key=score)["config"]
