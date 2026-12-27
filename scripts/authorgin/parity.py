"""用同一组手造图验证未合并 COO、上游 forward 和训练更新。"""
import copy
import os
import time

import numpy as np
import torch
from torch.nn import functional as F

from countgin.base import need, record
from . import exact, legacy, verify
from .gate import GRID, bound, configure, environment, official, root


def synthetic(util, classes):
    graphs, arrays = verify.synthetic(util, classes)
    edges = [exact.pack_one(len(g.g), g.edge_mat.numpy()) for g in graphs]
    return graphs, legacy.packed_arrays(arrays["n"], edges, arrays["y"])


def raw(ref, rows):
    return (torch.cat([g.node_features for g in rows]).to(ref.device),
            ref._GraphCNN__preprocess_neighbors_sumavepool(rows),
            ref._GraphCNN__preprocess_graphpool(rows),
            torch.tensor([g.label for g in rows], device=ref.device))


def double_reference(ref, items):
    # 保留上游建图和完整前向，只升类型。
    a = ref._GraphCNN__preprocess_neighbors_sumavepool
    p = ref._GraphCNN__preprocess_graphpool
    ref._GraphCNN__preprocess_neighbors_sumavepool = lambda rows: a(rows).double()
    ref._GraphCNN__preprocess_graphpool = lambda rows: p(rows).double()
    for x in items:
        x.node_features = x.node_features.double()
    return ref.double()


def clone_rng(device):
    return torch.cuda.get_rng_state() if device.type == "cuda" else torch.get_rng_state()


def restore(state, device):
    if device.type == "cuda":
        torch.cuda.set_rng_state(state)
    else:
        torch.set_rng_state(state)


def matrix_check(cls, util, device):
    checks = 0
    for i, (size, drop) in enumerate(GRID):
        classes = 2 if i % 3 else 5
        items, arrays = synthetic(util, classes)
        ref = verify.reference(cls, classes, drop, device)
        fast = exact.Raw(arrays, device)
        ids = np.arange(len(items))
        rng = np.random.RandomState(0)
        cases = [rng.permutation(ids)[:size] for _ in range(4)]
        cases += [ids[j:j+64] for j in range(0, len(ids), 64)]
        for idx in cases:
            exact.check_raw(raw(ref, [items[j] for j in idx]), fast.batch(idx))
            checks += 1
    return checks


def trajectory(cls, util, size, drop, classes, device, double, self_repeat=False):
    items, arrays = synthetic(util, classes)
    packed = exact.Raw(arrays, device)
    ref = verify.reference(cls, classes, drop, device)
    legacy.init_random()
    fast = exact.create(cls, classes, drop, device)
    if double:
        ref = double_reference(ref, items)
        fast.double()
    if self_repeat:
        fast = copy.deepcopy(ref)
    cast = exact.to_double if double else lambda b: b
    state, other = {}, {}
    opt = legacy.LegacyAdam(fast)
    close = verify.close
    for k, p in ref.state_dict().items():
        close("initial", p, fast.state_dict()[k], True)
    for step, epoch in enumerate([50, 50, 51, 51], 1):
        ids = legacy.batch_order(np.arange(len(items)), size)
        graphs = [items[j] for j in ids]
        batch = cast(packed.batch(ids))
        exact.check_raw(raw(ref, graphs), batch)
        for m in ref, fast:
            m.zero_grad(set_to_none=True)
        rng = clone_rng(device)
        x = ref(graphs)
        after = clone_rng(device)
        restore(rng, device)
        y = fast(graphs) if self_repeat else exact.forward(fast, batch)
        close("dropout-stream", after, clone_rng(device), True)
        close("train", x, y)
        lx = F.cross_entropy(x, torch.tensor([g.label for g in graphs], device=device))
        ly = F.cross_entropy(y, batch[-1])
        close("loss", lx, ly)
        lx.backward()
        ly.backward()
        for (k, v), (j, w) in zip(ref.named_parameters(), fast.named_parameters(), strict=True):
            need(k == j, "参数顺序")
            close("grad-"+k, v.grad, w.grad)
        verify.slow_step(ref, state, step, .01 if epoch == 50 else .005)
        if self_repeat:
            verify.slow_step(fast, other, step, .01 if epoch == 50 else .005)
        else:
            opt.step(legacy.rate(epoch))
        for k, p in ref.state_dict().items():
            close("update-"+k, p, fast.state_dict()[k])
    with torch.no_grad():
        before = copy.deepcopy(ref.state_dict())
        npc = np.random.get_state()
        start, gpu = torch.get_rng_state(), torch.cuda.get_rng_state()
        ref.eval()
        fast.eval()
        control, prediction, batches = [], [], []
        for j in range(0, len(items), 64):
            ref(items[j:j+64])
        for j in range(0, len(items), 64):
            rows = items[j:j+64]
            batch = cast(packed.batch(np.arange(len(items))[j:j+64]))
            exact.check_raw(raw(ref, rows), batch)
            control.append(ref(rows))
            prediction.append(fast(rows) if self_repeat else exact.forward(fast, batch))
            batches.append(batch)
        for k, p in ref.state_dict().items():
            close("eval-buffers", before[k], p, True)
        close("eval-cpu", start, torch.get_rng_state(), True)
        close("eval-gpu", gpu, torch.cuda.get_rng_state(), True)
        need(all(np.array_equal(x, y) for x, y in zip(npc, np.random.get_state(), strict=True)),
             "评估改变 NumPy 随机流")
        p, q = torch.cat(control), torch.cat(prediction)
        close("eval", p, q)
        close("class", p.argmax(1), q.argmax(1), True)
        if not self_repeat:
            correct, loss, ok = exact.evaluate(fast, batches)
            y = torch.as_tensor(arrays["y"], device=device)
            close("accuracy", (p.argmax(1) == y).sum(), correct, True)
            close("eval-loss", F.cross_entropy(p, y), loss)
            need(bool(ok), "非有限结果")


def gradients(net, run, labels):
    loss = F.cross_entropy(run(net), labels)
    loss.backward()
    return {k: p.grad.clone() for k, p in net.named_parameters() if p.grad is not None}


def float_probe(cls, util, device):
    items, arrays = synthetic(util, 5)
    net = verify.reference(cls, 5, 0., device)
    ids = legacy.batch_order(np.arange(len(items)), 32)
    small = [items[i] for i in ids]
    b = exact.Raw(arrays, device).batch(ids)
    exact.check_raw(raw(net, small), b)
    measures = {}
    for kind, matrix in zip(("adj", "pool"), b[1:3], strict=True):
        x = torch.randn((matrix.size(1), 64), device=device)
        ref = torch.spmm(matrix, x)
        delta = torch.stack([(ref-torch.spmm(matrix, x)).abs().max() for _ in range(100)])
        measures[kind] = [int((delta > 0).sum()), float(delta.max())]
    src = gradients(copy.deepcopy(net), lambda r: r(small), b[3])
    violations = {}
    for which in ("self", "packed"):
        for i in range(3):
            cur = copy.deepcopy(net)
            if which == "packed":
                exact.attach(cur)
            test = gradients(cur, (lambda r: r(small)) if which == "self"
                             else (lambda r: exact.forward(r, b)), b[3])
            mismatch = {}
            for k, g in src.items():
                error = (g-test[k]).abs()
                bad = error > (1e-5+1e-4*g.abs())
                if bool(bad.any()):
                    mismatch[k] = [int(bad.sum()), float(error[bad].max())]
            violations[f"{which}-{i}"] = mismatch
    print("FP32", measures, sorted(set().union(*violations.values())), flush=True)
    return dict(spmm=measures, gradient_outside=violations)


def optimizer(cls, device):
    ref = verify.reference(cls, 5, .5, device)
    fast = copy.deepcopy(ref)
    opt, state = legacy.LegacyAdam(fast), {}
    for step in range(1, 5):
        for (k, v), w in zip(ref.named_parameters(), fast.parameters(), strict=True):
            if k != "eps":
                v.grad = torch.randn_like(v)*10**(-3*step)
                w.grad = v.grad.clone()
        lr = .01 if step <= 2 else .005
        opt.step(lr)
        verify.slow_step(ref, state, step, lr)
        for k, v in ref.state_dict().items():
            verify.close("same-grad", v, fast.state_dict()[k])
    return verify.ERRORS["same-grad"]

def timing(cls, device, size):
    n = 510
    path = np.stack([np.arange(1, n), np.arange(n-1)])
    star = np.stack([np.arange(1, n), np.zeros(n-1, int)])
    coords = [exact.pack_one(n, np.concatenate([x, x[::-1]], 1)) for x in [path, star]]
    data = legacy.packed_arrays([n]*256, coords*128, np.arange(256) % 5)
    ds = exact.Raw(data, device)
    legacy.init_random()
    net = exact.create(cls, 5, .5, device)
    opt = legacy.LegacyAdam(net)
    torch.cuda.reset_peak_memory_stats()
    for step in range(120):
        if step == 20:
            torch.cuda.synchronize()
            start = time.monotonic()
        b = ds.batch(legacy.batch_order(np.arange(256), size))
        net.zero_grad(set_to_none=True)
        loss = F.cross_entropy(exact.forward(net, b), b[-1])
        loss.backward()
        opt.step(.01)
    torch.cuda.synchronize()
    need(bool(torch.isfinite(loss)), "压力测试")
    return dict(seconds100=time.monotonic()-start, peak_bytes=torch.cuda.max_memory_allocated())


def main():
    sha = bound()
    env = environment(True)
    device = configure()
    need(os.environ["MKL_CBWR"] == "COMPATIBLE" and torch.get_num_threads() == 1, "CPU 固定")
    cls, util = official()
    cpu = torch.device("cpu")
    verify.check_splits()
    verify.tiny_adam(device)
    counts = matrix_check(cls, util, device)
    print("GPU exact inputs", counts, flush=True)
    probe = float_probe(cls, util, device)
    adam = optimizer(cls, device)
    results = {}
    for kind, dev in [("cpu-self", cpu), ("cpu-fp32", cpu), ("gpu-fp64", device)]:
        verify.ERRORS.clear()
        verify.CHECKS.clear()
        for i, (size, drop) in enumerate(GRID):
            trajectory(cls, util, size, drop, 2 if i % 3 else 5, dev,
                       kind == "gpu-fp64", kind == "cpu-self")
            print(kind, size, drop, max(verify.ERRORS.values()), flush=True)
        results[kind] = dict(checks=dict(verify.CHECKS), maximum_errors=dict(verify.ERRORS))
    speeds = {str(size): timing(cls, device, size) for size in (32, 128)}
    print(speeds, flush=True)
    print(record(root()/"reports"/("equivalence-"+sha[:10]+".json"), dict(
        commit=sha, environment=env, results=results, synthetic=speeds,
        raw_batches_checked=counts, fp32_probe=probe, same_grad_adam=adam,
        old_adam_double=True, folds=True, sampling=True, schedule=True,
        device=torch.cuda.get_device_name(), mkl=os.environ["MKL_CBWR"])))


if __name__ == "__main__":
    main()
