"""一遍前向同时收集原分数、连续直达项、四层均值和邻边统计。"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext

import numpy as np
import torch
from torch_geometric.nn import global_mean_pool

from gin_dose_train import check_state, deterministic
from gin_inputs import make_loader
from gin_noise import require
from readout_edges import crosscheck, priorities, reduce_graph


@contextmanager
def taps(model, mode):
    held, handles = {}, []

    def hook(key, take_input):
        def callback(mod, args, out):
            require(key not in held, "同一批中重复取特征")
            held[key] = (args[0] if take_input else out).detach()
        return callback

    try:
        if mode != "plain":
            handles.append(model.embed.register_forward_hook(hook("x0", False)))
        if mode in ("old", "sync"):
            handles.append(model.head.register_forward_hook(hook("head", True)))
            for i, layer in enumerate(model.blocks):
                handles.append(layer.relu.register_forward_hook(hook((i, "branch"), False)))
                if mode == "sync":
                    handles.append(layer.relu.register_forward_hook(hook((i, "current"), True)))
        yield held
    finally:
        for h in handles:
            h.remove()
        held.clear()


def reduce_one(routine, batch_edges, ptr, edge_ptr, codes, current, seed, part, index, offset, verify):
    lo, hi = ptr[offset:offset+2]
    edges = batch_edges[:, edge_ptr[offset]:edge_ptr[offset+1]]-lo
    x = codes[:, lo:hi]
    a = current[:, lo:hi]
    ranks = priorities(seed, part, index, x.shape)
    output = reduce_graph(routine, edges, x, a, ranks)
    err = crosscheck(output, edges, x, a, ranks) if verify else None
    return *output, err


def submit(pool, routine, batch, held, seed, part, start, verify):
    values = torch.stack([held[i, "branch"] for i in range(4)])
    require(values.ndim == 4 and values.shape[1] == 8 and values.size(-1) == 146
            and ((values == 0) | (values == 1)).all().item(), "非八步二值发放")
    weights = (1 << torch.arange(8, device=values.device)).float()[None, :, None, None]
    codes = (values*weights).sum(dim=1).to(torch.uint8).cpu().numpy()
    currents = []
    for i in range(4):
        x = held[i, "current"]
        require(x.ndim == (2 if i == 0 else 3) and (i == 0 or x.shape[0] == 8), "电流轴错误")
        currents.append(x.double() if i == 0 else x.mean(dim=0, dtype=torch.float64))
    a = torch.stack(currents).cpu().numpy()
    edges = batch.edge_index.cpu().numpy()
    ptr, groups = batch.ptr.cpu().numpy(), batch.batch.cpu().numpy()
    owner = groups[edges[0]]
    require(np.array_equal(owner, groups[edges[1]]) and (np.diff(owner) >= 0).all(),
            "图间串边或边顺序异常")
    ends = np.r_[0, np.bincount(owner, minlength=batch.num_graphs).cumsum()]
    return [pool.submit(reduce_one, routine, edges, ptr, ends, codes, a, seed,
                        part, start+i, i, verify and start+i < 3) for i in range(batch.num_graphs)]


def collect(dest, pending, start):
    for index, future in enumerate(pending, start):
        out, counts, error = future.result()
        dest["edge"][index] = out
        dest["counts"][index] = counts
        if error is not None:
            dest["checked_error"] = np.array(max(error, float(dest.get("checked_error", 0.))),
                                              dtype=np.float64)
            dest["checks"] = np.array(int(dest.get("checks", 0))+1, dtype=np.int64)


@torch.no_grad()
def extract(model, data, device, seed, part, mode, routine=None, workers=1):
    """在 CPU 归约上一批的同时进行下一批前向。不会保留完整的节点序列。"""
    require(mode in ("old", "sync", "center", "plain") and (routine is not None) == (mode == "sync")
            and part in ("R", "V", "W") and not (part == "W" and mode == "old")
            and workers > 0, "未经登记的提取")
    n = len(data)
    state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    dest = dict(logits=np.empty((n, 10), np.float32), label=np.empty(n, np.int64))
    if mode in ("sync", "old"):
        dest["means"] = np.empty((n, 5, 146), np.float64)
    if mode == "center":
        dest["m0"] = np.empty((n, 146), np.float64)
    if mode == "sync":
        dest["edge"] = np.empty((n, 4, 11, 146), np.float64)
        dest["counts"] = np.empty((n, 4, 5), np.int64)
    pool = ThreadPoolExecutor(max_workers=workers) if mode == "sync" else nullcontext()
    pending, offset, first = [], 0, 0
    with pool as executor, deterministic(model, device), taps(model, mode) as held:
        for host in make_loader(data, 128, pin=device.type == "cuda"):
            batch = host.to(device, non_blocking=True)
            sl = slice(first, first+batch.num_graphs)
            scores = model(batch)
            require(scores.shape == (batch.num_graphs, 10) and scores.dtype == torch.float32,
                    "分类分数错误")
            dest["logits"][sl] = scores.cpu().numpy()
            dest["label"][sl] = batch.y.reshape(-1).cpu().numpy()
            if mode != "plain":
                m0 = global_mean_pool(held["x0"].double(), batch.batch, batch.num_graphs)
                if mode == "center":
                    dest["m0"][sl] = m0.cpu().numpy()
                else:
                    means = [m0]
                    for i in range(4):
                        x = held[i, "branch"].double()
                        means.append(global_mean_pool(x.mean(0) if x.ndim == 3 else x,
                                                      batch.batch, batch.num_graphs))
                    dest["means"][sl] = torch.stack(means, dim=1).cpu().numpy()
                    if mode == "old":
                        head = held["head"]
                        if head.ndim == 2:
                            head = head.unsqueeze(0)
                        if first == 0:
                            dest["pooled"] = np.empty((n, head.size(0), 146), np.float32)
                        dest["pooled"][sl] = head.transpose(0, 1).cpu().numpy()
            if mode == "sync":
                collect(dest, pending, offset)
                pending = submit(executor, routine, batch, held, seed, part, first, part == "R")
                offset = first
            held.clear()
            first = sl.stop
        collect(dest, pending, offset)
    check_state(model, state)
    require(first == n and all(np.isfinite(v).all() for v in dest.values())
            and np.array_equal(dest["label"], data.y.reshape(-1).numpy()), "图数、顺序或归约非有限")
    return dest
