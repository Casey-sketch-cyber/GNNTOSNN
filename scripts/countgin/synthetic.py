"""仅生成合成图，用于对照实现的自动检查和服务器定时，不读数据目录。"""
import time

import numpy as np
import torch
from torch.nn import functional as F

from .base import DATA
from .batch import Bank
from .network import Classifier
from .spec import BATCH, NETS


def synthetic(key, graphs, n, seed, heavy=False):
    rng = np.random.default_rng(seed)
    sizes = rng.integers(n//2, n+n//2, graphs)
    if heavy:
        sizes[::BATCH] = 3800
    ptr = np.r_[0, np.cumsum(sizes)].astype(np.int32)
    blocks = []
    for i, size in enumerate(sizes):
        j = np.arange(1, size, dtype=np.int32)
        src = rng.integers(0, j, dtype=np.int32)
        src[:size//5] = 0
        if size >= 3800:
            src[:3100] = 0
        extra = np.arange(5, size, 5)
        u2 = (src[extra-1]+1) % extra
        blocks.append(np.stack([np.r_[src, u2], np.r_[j, extra]])+ptr[i])
    edges = np.concatenate(blocks, axis=1).astype(np.int32)
    eptr = np.r_[0, np.cumsum([len(e[0]) for e in blocks])].astype(np.int32)
    colors = np.zeros((6, int(ptr[-1])), np.int32)
    if key == "n1":
        colors[0] = rng.integers(0, 37, size=ptr[-1])
    for h in range(1, 6):
        colors[h] = rng.integers(0, 12*h, size=ptr[-1])
    return dict(ptr=ptr, eptr=eptr, edge=edges, swap=edges.copy(), colors=colors,
                y=rng.integers(0, DATA[key][2], size=graphs, dtype=np.int32))


def setup():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def bench(key, methods, count, n, steps, heavy=True):
    setup()
    torch.manual_seed(5301)
    d = synthetic(key, count, n, 5301, heavy)
    bank = Bank(d, key, "cuda")
    rng = np.random.default_rng(5303)
    for method in methods:
        net = Classifier(key, method, bank.width, .4, bank.degree_mean).cuda()
        opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=1e-4, fused=True)
        torch.cuda.reset_peak_memory_stats()
        for t in range(steps+5):
            if t == 5:
                torch.cuda.synchronize()
                start = time.monotonic()
            ids = rng.choice(count, BATCH, replace=False)
            b = bank.batch(ids, net.with_d, net.switched)
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(net(b), b.target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            opt.step()
        torch.cuda.synchronize()
        ms = 1000*(time.monotonic()-start)/steps
        assert torch.isfinite(loss).item()
        print(key, method, BATCH, round(ms, 3), "ms", torch.cuda.max_memory_allocated()//2**20,
              "MiB", flush=True)


if __name__ == "__main__":
    bench("r5", NETS, 3*BATCH, 509, 25)
    bench("n1", ("gind", "meand", "pna", "broadcast"), 3*BATCH, 30, 25, False)
