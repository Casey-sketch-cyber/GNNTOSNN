"""仅合成输入。核对 05b 所用极值聚合的并列反传，不训练、不改已封存的程序。"""
import os
import sys
from pathlib import Path

import numpy as np
import torch

from countgin.base import ROOT, digest, guarded, load_json, need, record, stamp
from countgin.batch import Bank
from countgin.network import Block, Classifier, WIDTH, adjacent, mean_adjacent, multi, pool, segments
from countgin.runtime import versions
from countgin.schedule import check_gpu
from countgin.synthetic import setup


def close(a, b):
    torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def symmetric(x, lengths, how):
    """仅作合成参照。保留极值前向，并列位置均分符号任意的上游梯度。"""
    top = segments(x.detach(), lengths, how)
    owner = torch.repeat_interleave(lengths, output_size=len(x))
    ties = x.detach() == top.index_select(0, owner)
    count = segments(ties.to(x.dtype), lengths).clamp_min(1)
    offset = segments((x-x.detach())*ties, lengths)
    return top+offset/count


def verify_input(device, dtype, k, how, sign):
    # 第一列 k+1 项并列，第二列前 k 项并列（k=1 为唯一极值），含两个空段。
    x = torch.zeros((k+1, 2), dtype=dtype, device=device)
    x[-1, 1] = 3 if how == "min" else -3
    x.requires_grad_()
    lengths = torch.tensor([0, k+1, 0], device=device)
    direct = (torch.amin if how == "min" else torch.amax)(x, dim=0)
    calc = segments(x, lengths, how)[1]
    fixed = symmetric(x, lengths, how)[1]
    close(calc, direct)
    close(fixed, direct)
    weights = torch.full_like(direct, sign)
    ref, raw, equal = (torch.autograd.grad(y, x, weights)[0] for y in (direct, calc, fixed))
    exact = torch.full_like(x, sign)
    exact[:, 0] /= k+1
    exact[:, 1] /= k
    exact[-1, 1] = 0
    close(ref, exact)
    close(equal, exact)
    close(equal.sum(0), weights)
    # 每个位置一起平移时，非空段的输出也必须平移同样的量。
    eps = 2.**-12
    with torch.no_grad():
        delta = (segments(x+eps, lengths, how)[1]-segments(x-eps, lengths, how)[1])/(2*eps)
        close(weights*delta, weights)
    total = segments(x, lengths)[1]
    close(total, x.sum(0))
    close(torch.autograd.grad(total, x, weights)[0], weights.expand_as(x))
    # 负向并列时，检验是否与“每个并列项都收到完整梯度”的推断相符。
    repeated = (exact != 0).to(dtype)*sign
    if torch.allclose(raw, exact, atol=1e-5, rtol=1e-5):
        flag = "matches"
    else:
        need(sign < 0, "非负方向与参照不同")
        close(raw, repeated)
        flag = "negative_tie_repeated"
    return dict(k=k, reduce=how, upstream=sign, result=flag, observed=raw.sum(0).tolist(),
                correct=equal.sum(0).tolist(), direct=ref.sum(0).tolist())


def star(device, n=4):
    # 一个星图和一个孤立点。第一类输入为常数。
    edges = np.array([[0]*n, list(range(1, n+1))], dtype=np.int32)
    b = Bank(dict(ptr=np.array([0, n+1, n+2]), eptr=np.array([0, n, n]),
                  edge=edges, swap=edges, colors=np.zeros((6, n+2), np.int32)), "rb", device)
    return b.batch(np.arange(2), True, False), b.degree_mean


def alternate(sent, b, avg, mode):
    # 对照 1 直接从手写星图逐点取邻居，对照 2 在相同分段布局上验证均分写法。
    if mode == "list":
        rows = []
        for neighbors in ([1, 2, 3, 4], [0], [0], [0], [0]):
            z = torch.stack([sent[i] for i in neighbors])
            mu = z.mean(0)
            sd = ((z.square().mean(0)-mu.square()).clamp_min(0)+1e-5).sqrt()
            rows.append(torch.cat([mu, sd, z.amin(0), z.amax(0)]))
        rows.append(torch.zeros_like(rows[0]))
        a = torch.stack(rows)
    else:
        z = sent.index_select(0, b.neighbor)
        mu = segments(z, b.lengths)/b.degree.clamp_min(1)
        moment = segments(z.square(), b.lengths)/b.degree.clamp_min(1)
        sd = ((moment-mu.square()).clamp_min(0)+1e-5).sqrt()
        a = torch.cat([mu, sd, symmetric(z, b.lengths, "min"),
                       symmetric(z, b.lengths, "max")], 1)
        a = torch.where(b.degree > 0, a, 0.)
    scale = torch.where(b.degree > 0, b.degree.log1p()/avg, 1.)
    return torch.cat([a, a*scale, a/scale], 1)


def star_run(device, dtype, leaf, sign):
    b, avg = star(device)
    layer = Block("pna", b.h.shape[1], avg).to(device=device, dtype=dtype).eval()
    with torch.no_grad():
        layer.send.weight.zero_()
        layer.send.weight[0, 0] = 1
        layer.send.bias.zero_()
    h = b.h.to(dtype).clone()
    h[1:5, 0] = torch.tensor(leaf, device=device, dtype=dtype)
    s = layer.send(h)
    need(s[1:5, 0].tolist() == list(leaf), "预设并列被线性运算改变")
    raw, ref, equal = multi(s, b, avg), alternate(s, b, avg, "list"), alternate(s, b, avg, "safe")
    close(raw, ref)
    close(equal, ref)
    need(torch.isfinite(raw).all() and not raw[-1].count_nonzero(), "孤立点")
    weight, bias = layer.send.weight, layer.send.bias

    def grad(t):
        u, v = torch.autograd.grad(sign*t, (weight, bias), retain_graph=True)
        return torch.stack([u[0, 0], v[0]])

    close(grad(raw[-1].sum()), torch.zeros(2, device=device, dtype=dtype))
    # 同时给中心节点的三个统计通道混合符号，仅断言两种参照相符，原版另记。
    def mix(y):
        return y[0, 2*WIDTH] - y[0, 3*WIDTH]/2 + y[0, 0]/4
    close(grad(mix(equal)), grad(mix(ref)))
    for y, target in ((adjacent(s, b)[0, 0], s[1:5, 0].sum()),
                      (mean_adjacent(s, b)[0, 0], s[1:5, 0].mean())):
        close(y, target)
        close(grad(y), grad(target))
    results = {}
    for i, name in enumerate(("mean", "std", "min", "max")):
        idx = i*WIDTH
        rg, dg, eg = (grad(bank[0, idx]) for bank in (raw, ref, equal))
        close(eg, dg)
        if i < 2:
            close(rg, dg)
            continue
        extreme = (min if i == 2 else max)(leaf)
        multiplicity = leaf.count(extreme)
        expected = torch.tensor([sign*extreme, sign], device=device, dtype=dtype)
        close(dg, expected)
        if torch.allclose(rg, expected, atol=1e-5, rtol=1e-5):
            result = "matches"
        else:
            need(sign < 0 and multiplicity > 1, "星图中意外失配")
            close(rg, expected*multiplicity)
            result = "negative_tie_repeated"
        # 三路分别缩放后，实际进入原始极值的是三路合流的梯度。
        scale = b.degree[0, 0].log1p()/avg
        def merged(bank):
            return bank[0, idx] + bank[0, idx+4*WIDTH]/4 - bank[0, idx+8*WIDTH]/4
        combine = 1+scale/4-1/(scale*4)
        need(combine.item() > 0, "合流符号")
        a, b_ref, c = (grad(merged(z)) for z in (raw, ref, equal))
        close(b_ref, expected*combine)
        close(c, b_ref)
        close(a, rg*combine)
        fd = None
        if dtype == torch.float64:
            def value(dw, db):
                # 只扰动共享线性投影的一个权重或偏置，不走优化器。
                with torch.no_grad():
                    w, v = weight.detach().clone(), bias.detach().clone()
                    w[0, 0] += dw
                    v[0] += db
                    x = torch.nn.functional.linear(h, w, v)
                    return sign*multi(x, b, avg)[0, idx]
            eps = 2.**-12
            fd = torch.stack([(value(eps, 0)-value(-eps, 0))/(2*eps),
                              (value(0, eps)-value(0, -eps))/(2*eps)])
            close(fd, expected)
        results[name] = dict(result=result, count=multiplicity, observed=rg.tolist(),
                             correct=eg.tolist(), dense=dg.tolist(),
                             combined=a.tolist(), combined_dense=b_ref.tolist(),
                             finite_difference=fd.tolist() if fd is not None else None)
    return dict(leaves=leaf, upstream=sign, mixed=grad(mix(raw)).tolist(),
                mixed_reference=grad(mix(ref)).tolist(), **results)


def network_check(device, name):
    # 与三层模型共用同一套随机初值，在 eval 下比较反传。无训练、无更新。
    torch.manual_seed(5305)
    n = 64 if name == "pna" else 4
    b, avg = star(device, n)
    net = Classifier("rb", name, b.h.shape[1], 0., avg).to(device).eval()
    a = torch.zeros((n+2, n+2), device=device)
    a[0, 1:n+1] = a[1:n+1, 0] = 1

    def reference():
        x, states = b.h, [b.h]
        for layer in net.layers:
            if name == "pna":
                y = torch.cat([x, alternate(layer.send(x), b, avg, "safe")], dim=1)
            else:
                # 对 05b 的两个主对照，用逐项索引的稠密邻接作参照。
                dense = torch.where(a[:, :, None] > 0, x[None, :, :], 0.)
                terms = dense.double() if name == "meand" else dense
                neighbor = sum(terms.unbind(1))
                if name == "meand":
                    neighbor = neighbor/b.degree.clamp_min(1)
                y = x+neighbor.to(x.dtype)
            x = layer.transform(y)
            states.append(x)
        stacked = pool(torch.cat(states, dim=-1).double(), b)
        return net.head((stacked/b.sizes[:, None]).to(b.h.dtype))

    def backward(logits):
        net.zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1], device=device)).backward()
        params = list(net.parameters())

        def flat():
            return torch.cat([p.grad.detach().flatten() for p in params]).double()
        before = flat()
        group = net.layers[0].send if name == "pna" else net.layers[0].transform[0]
        first = torch.cat([group.weight.grad.flatten(), group.bias.grad]).detach().double()
        norm = torch.nn.utils.clip_grad_norm_(params, 2., error_if_nonfinite=True)
        after = flat()
        need(torch.isfinite(before).all() and torch.isfinite(after).all(), "梯度非有限")
        return before, after, first, norm.item()

    actual, control = net(b), reference()
    close(actual, control)
    g, post, entry, norm = backward(actual)
    good, target, ref_entry, ref_norm = backward(control)
    if name != "pna":
        close(g, good)
        close(post, target)
    return dict(model=name, max_logit_error=(actual-control).detach().abs().max().item(),
                full_l2_delta=torch.linalg.vector_norm(g-good).item(),
                first_linear_l2_delta=torch.linalg.vector_norm(entry-ref_entry).item(),
                norm=norm, reference_norm=ref_norm,
                post_clip_l2_delta=torch.linalg.vector_norm(post-target).item(),
                post_clip_cosine=torch.nn.functional.cosine_similarity(post, target, dim=0).item())


def investigate(device, dtype):
    torch.manual_seed(5305)
    plain = [verify_input(device, dtype, k, how, g) for k in (1, 2, 3, 4, 64, 3000)
             for how in ("min", "max") for g in (-1., 0., 1.)]
    graphs = [star_run(device, dtype, x, g)
              for x in ([1, 2, 3, 4], [1, 1, 3, 3], [1, 1, 1, 1]) for g in (-1., 0., 1.)]
    flags = {v["result"] for v in plain if v["upstream"] < 0}
    cases = {v[how]["result"] for v in graphs for how in ("min", "max")
             if v[how]["count"] > 1 and v["upstream"] < 0}
    need(len(flags) == len(cases) == 1, "不同重数或极值的行为不一，须单列复核")
    network = [network_check(device, m) for m in ("gind", "meand", "pna")] if dtype == torch.float32 else []
    return dict(device=device, dtype=str(dtype), network=network, direct_negative=next(iter(flags)),
                star_negative=next(iter(cases)), direct=plain, star=graphs)


def main(path):
    version, app = guarded("extrema", "05b-extrema-approved.json", [Path(__file__)])
    need(app["scope"] == "synthetic-only" and app["seed"] == 5305 and
         app["evidence"] == "c4cdd26c7106fb8331de856683666833b4c321a4", "范围")
    need(not path.exists() and path.parent.is_dir() and not path.resolve().is_relative_to(ROOT),
         "仅允许仓库外的新文件")
    options = dict(CUDA_VISIBLE_DEVICES="0", CUDA_DEVICE_ORDER="PCI_BUS_ID",
                   CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1",
                   MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    need(all(os.environ.get(k) == v for k, v in options.items()), "启动环境不符")
    # 在分配 CUDA 张量前，使用与正式训练相同的双卡空闲和进程检查。
    gpu_check = check_gpu()
    print("GPU preflight", gpu_check, flush=True)
    root = ROOT/"results/reddit-gin"
    env = versions(load_json(root/"manifest.json", app["manifest"])["packages"], full=True)
    need(env == load_json(root/"fitted.json", app["fitted"])["environment"], "不可换环境")
    setup()
    need(torch.cuda.device_count() == 1 and torch.cuda.get_device_name(0) == "NVIDIA RTX 6000D",
         "验证须同机且仅一张可见显卡")
    report = {"synthetic": True, "optimizer_steps": 0, "version": version, "environment": env,
              "seed": app["seed"], "probe": digest(__file__), "start": stamp(),
              "options": options, "free_devices_checked": len(gpu_check)}
    out = [investigate(device, dtype) for device in ("cpu", "cuda")
           for dtype in (torch.float32, torch.float64)]
    report.update(checks=out, finish=stamp())
    print(record(path, report))
    for item in out:
        print(item["device"], item["dtype"], item["direct_negative"], item["star_negative"])


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
