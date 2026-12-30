"""只在服务器运行的人造检查。没有 05d 的种子、样本、正式入口或目录。"""
from __future__ import annotations

import argparse
from collections import Counter
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np
import torch
from torch.nn import functional as F

from authorgin import operators as op
from .common import NEURAL, check, date, eligible, record
from .neural import Bank, Net, conf
from .train import fit_one


def sample(n, seed, large=False):
    rng = np.random.default_rng(seed)
    graphs, labels = [], []
    for k in range(n):
        nodes = int(rng.integers(105, 215) if large else rng.integers(6, 16))
        u = list(range(1, nodes))
        if k % 3 == 0:
            edges = [(0, j) for j in u]
        elif k % 3 == 1:
            edges = [(j-1, j) for j in u]
        else:
            edges = [(int(rng.integers(j)), j) for j in u]
        if k % 4 == 2:
            edges = sorted(set(edges + [(j-1, j) for j in u]))
        if large and k % 3 != 2:
            # 链连一个高次点，星图增加一条路径，覆盖每图边数接近点数两倍的情形。
            edges = sorted(set(edges + [(0, j) for j in u] + [(j-1, j) for j in u]))
        graphs.append(dict(x=rng.integers(0, 4, size=nodes).tolist(), edges=edges))
        labels.append(k % 2)
    return graphs, labels


def dense(b):
    x = torch.zeros((len(b.x),)*2, device=b.x.device, dtype=torch.float64)
    x[b.row, b.col] = 1
    return x


def ref_gat(m, x, a):
    h = m.proj(x).view(len(x), 4, -1)
    u, v = (h*m.a[0]).sum(-1), (h*m.a[1]).sum(-1)
    logits = F.leaky_relu(v[:, None]+u[None, :], .2)
    keep = a.bool() | torch.eye(len(x), device=x.device, dtype=torch.bool)
    w = torch.softmax(logits.masked_fill(~keep[:, :, None], -torch.inf), dim=1)
    return torch.einsum("ijh,jhd->ihd", w, h).flatten(1) + m.bias


def ref_pna(m, x, a):
    msg = m.msg(x)
    values = []
    for i, mask in enumerate(a.bool()):
        block = msg[mask]
        avg = block.mean(0)
        sd = ((block.square().mean(0)-avg.square()).clamp_min(0)+1.e-5).sqrt()
        z = torch.stack((avg, sd, block.amin(0), block.amax(0)), 0)
        f = min(4., max(.25, np.log1p(len(block))/m.average))
        y = torch.cat((x[i:i+1], z, z*f, z/f)).chunk(4, dim=1)
        values.append(torch.cat([v.flatten() @ m.weight[j] + m.bias[j] for j, v in enumerate(y)]))
    return m.mix(F.relu(torch.stack(values)))


def reference(device):
    torch.manual_seed(9551)
    graphs, labels = sample(5, 1219)
    bank = Bank(graphs, labels, device)
    b = bank.batch(np.array([2, 0, 1]))
    a = dense(b)
    close = torch.testing.assert_close
    close(a.sum(1).long(), b.deg)
    close(b.col[b.rev], b.row)
    close(b.row[b.rev], b.col)
    close(b.owner[b.row], b.owner[b.col])
    close(b.y.cpu(), torch.tensor([0, 0, 1]))
    close(b.x[:, :4].argmax(1).cpu(), torch.tensor(sum((graphs[j]["x"] for j in (2, 0, 1)), [])))
    close(b.x[:, 5:].argmax(1), b.deg.clamp_max(16)-1)
    x = torch.randn((len(b.x), 8), dtype=torch.float64, device=device, requires_grad=True)
    eye = torch.eye(len(x), device=device, dtype=x.dtype)
    s = (a + eye).sum(1).rsqrt()
    for y, target in ((op.gcn(x, b), (a+eye) @ (x*s[:, None])*s[:, None]),
                      (op.graph_sum(x, b), F.one_hot(b.owner).T.double() @ x),
                      (op.adjacent(x, b), a @ x)):
        close(y, target, atol=1.e-9, rtol=1.e-8)
        vector = torch.randn_like(target)
        dx, = torch.autograd.grad(y, x, vector)
        reference_dx, = torch.autograd.grad(target, x, vector)
        close(dx, reference_dx, atol=1.e-7, rtol=1.e-6)
    for layer, ref in ((op.Attention(8, 0.), ref_gat), (op.PNA(8, bank.avg), ref_pna)):
        layer = layer.to(device).double()
        params = (x, *layer.parameters())
        fast = layer(x, b)
        slow = ref(layer, x, a)
        close(fast, slow, atol=1.e-9, rtol=1.e-8)
        grad = torch.randn_like(fast)
        ga = torch.autograd.grad(fast, params, grad)
        gb = torch.autograd.grad(slow, params, grad)
        for u, v in zip(ga, gb, strict=True):
            close(u, v, atol=1.e-7, rtol=1.e-6)
    for how in ("min", "max"):
        z = torch.zeros((len(b.row), 3), dtype=x.dtype, device=device, requires_grad=True)
        out = op.Extreme.apply(z, b.deg, b.row, how)
        grad = torch.tensor([2., -3., 0.], device=device, dtype=x.dtype).expand_as(out)
        back, = torch.autograd.grad(out, z, grad)
        close(back, (grad/b.deg[:, None]).index_select(0, b.row))
        # 每个非空分段只保留前两条边并列，其余边的梯度必须为零。
        local = torch.arange(len(b.row), device=device) - (b.deg.cumsum(0)-b.deg)[b.row]
        check((local >= 2).any().item(), "partial ties missing")
        partial = (local >= 2).double()[:, None].expand(-1, 3).contiguous()
        trial = (partial if how == "min" else -partial).requires_grad_()
        output = op.Extreme.apply(trial, b.deg, b.row, how)
        got, = torch.autograd.grad(output, trial, grad)
        expect = (grad/b.deg.clamp_max(2)[:, None])[b.row]*(local < 2)[:, None]
        close(got, expect, atol=0., rtol=0.)
    pna = op.PNA(8, bank.avg).double().to(device)
    repeated = torch.full_like(x, .25, requires_grad=True)
    tie = pna(repeated, b)
    dense_tie = ref_pna(pna, repeated, a)
    close(tie, dense_tie, atol=1.e-9, rtol=1.e-8)
    weights = torch.randn_like(tie)
    weights[0, :3] = x.new_tensor([2., -3., 0.])
    params = (repeated, *pna.parameters())
    actual = torch.autograd.grad(tie, params, weights)
    expected = torch.autograd.grad(dense_tie, params, weights)
    for u, v in zip(actual, expected, strict=True):
        check(torch.isfinite(u).all().item(), "zero variance")
        close(u, v, atol=1.e-7, rtol=1.e-6)
    direction = torch.randn_like(x)
    weight = torch.randn_like(x)
    derivative, = torch.autograd.grad((pna(x, b)*weight).sum(), x)
    with torch.no_grad():
        h = 1.e-6
        empirical = ((pna(x+h*direction, b)-pna(x-h*direction, b))*weight).sum()/(2*h)
    close((derivative*direction).sum(), empirical, atol=2.e-5, rtol=1.e-4)
    return dict(dense=True, gradients=True, split_extremes=True, finite_difference=True,
                partial_ties=True, tied_pna=True, dense_reductions=True)


def architecture(device):
    torch.manual_seed(9552)
    graphs, labels = sample(16, 1220)
    bank = Bank(graphs, labels, device)
    x = bank.batch(np.arange(12))
    isolate = bank.batch(np.array([1, 0, 2]))
    rng = np.random.default_rng(123)
    change = []
    for g in graphs[:3]:
        p = rng.permutation(len(g["x"]))
        colors = np.array(g["x"])[np.argsort(p)]
        change.append(dict(x=colors.tolist(), edges=[sorted((int(p[i]), int(p[j])))
                                                    for i, j in g["edges"]]))
    changed = Bank(change, None, device).fixed()[0]
    # 同阶三正则的人造图，点数在 05d 边界图范围以外。
    ring = [(i, (i+1) % 32) for i in range(32)]
    a = ring+[(i, i+16) for i in range(16)]
    c = ring+[(i, i+2) for i in range(32) if i % 4 < 2]
    controls = Bank([dict(x=[0]*32, edges=e) for e in (a, c)], None, device).fixed()[0]
    worst, tried = 0., 0
    for alg in NEURAL:
        for k in range(8):
            model = Net(alg, k, bank.avg).to(device)
            logits = model(x)
            F.cross_entropy(logits, x.y).backward()
            check(all(p.grad is not None and torch.isfinite(p.grad).all().item()
                      for p in model.parameters()), "gradient checks")
            model.eval()
            with torch.no_grad():
                z = model(x)[:3]
                w = model(isolate)[[1, 0, 2]]
                reorder = model(changed)
                regular = model(controls)
                for i, j in ((z, w), (z, reorder), (regular[0], regular[1])):
                    torch.testing.assert_close(i, j, atol=2.e-5, rtol=2.e-4)
                    worst = max(worst, float((i-j).abs().max()))
            tried += 1
    return dict(nets=tried, max_abs=worst)


def packages(directory):
    from .corpus import subsample, transient, source_rows
    from .features import wl_features, stats
    from .audit_fit import validate_neural, validate_classic
    from . import classic, train
    for part, width in (("train", 64), ("validation", 16)):
        for k in (2, 8):
            m = 16*width//k
            blocks = {str(i): [((i, j), 2*(m*i+j), 2*(m*i+j)+1) for j in range(m)]
                      for i in range(k)}
            groups = subsample("B2", part, blocks)
            check(groups == subsample("B3", part, blocks) and
                  len({r[0] for g in groups[:8] for r in g}) == 8*width, "draws")
            check(all(set(Counter(x[0][0] for x in bag).values()) == {width//k}
                      for bag in groups[:8]), "balance")
    protected = directory/"testsealed.json"
    record(protected, {"scope": "demo"}, 0)
    with transient(protected) as data:
        check(protected.stat().st_mode & 0o777 == 0, "seal before parse")
    subprocess.run([sys.executable, "-B", "-c", """
from pathlib import Path
import sys
from synrace.common import allow_only
work = Path(sys.argv[1])
ok = work / "allowed"
bad = work / "other"
ok.touch()
bad.touch()
allow_only(work/"raw", work, [ok])
ok.read_bytes()
try:
    bad.read_bytes()
except PermissionError:
    pass
else:
    raise ValueError("unassigned file readable")
""", str(directory)], check=True)
    for phase, split, kind in [("blind", "large", "labels"), ("prepare", "held", "graphs"),
                                ("score", "boundary", "labels"), ("blind", "held", "pairs")]:
        try:
            source_rows(directory, {}, phase, "M", split, kind)
        except ValueError:
            pass
        else:
            raise ValueError("phase allowed")
    unseen = [dict(x=[1, 1, 2, 2], edges=[(0, 1), (1, 2), (2, 3), (0, 3)])]
    known = [dict(x=[0, 0], edges=[(0, 1)])]
    vocab = wl_features(known, False, 3)[2]
    shapes = [len(row) for row in vocab]
    mat, norm, _ = wl_features(unseen, False, 3, vocab)
    check(all(row.nnz == 0 for row in mat) and all(v[0] == 8 for v in norm)
          and shapes == [len(row) for row in vocab], "unknown WL colors")
    tv = (sample(64, 1221), sample(32, 1222))
    sets = {"held": sample(10, 1223)[0], "large": sample(10, 1224)[0]}
    check(stats(sets["held"]).shape == (10, 2940), "stats dimension")
    models = directory/"toy"
    models.mkdir()
    info = classic.fit("M", 0, tv, models)
    classic_count = validate_classic("M", 0, info, models, (64, 32))
    preds = classic.blind(info, models, sets)
    check(all(len(p["tree"][0]) == 10 for p in preds.values()), "classic blind")
    budget = (16, 4, 2)
    nt = 0
    for name in NEURAL:
        path = directory/name
        path.mkdir()
        result = train.train_bag("B2", 0, name, tv, path, "cpu", trial_budget=budget)
        check(eligible("B2", name, result["chosen"]), "degenerate grid")
        nt += validate_neural("B2", 0, name, result, path, (64, 32, budget))
        pred = train.blind_bag(name, result, path, sets, "cpu")
        check(len(pred["large"][name]) == 2, "confirmation count")
        try:
            validate_neural("B2", 0, name, result, path)
        except ValueError:
            pass
        else:
            raise ValueError("toy accepted in real mode")
    return dict(classic_fits=classic_count, network_fits=nt, isolation=True,
                frozen_vocabulary=True, blind_roundtrip=True)


def pressure(path, device):
    from .common import schedule
    measures = {}
    torch.cuda.reset_peak_memory_stats()
    for bag in (0, 8):
        n = 128 if bag == 0 else 2048
        train = Bank(*sample(n, 9590+bag, True), device)
        validation = Bank(*sample(n//4, 9580+bag, True), device)
        tb, vb = train.fixed(), validation.fixed()
        size, freq, cap = schedule(bag)
        for i, alg in enumerate(NEURAL):
            k = 4 + (i % 2)
            out = fit_one(alg, k, 9510+i, train, tb, vb, path/f"{bag}-{alg}.pt",
                          (size, freq, 3))
            check(out["ticks"] == 3, "short pressure")
            measures[f"{bag}-{alg}"] = dict(ms_per_step=1000*out["seconds"]/out["updates"],
                                            steps=out["updates"], parameters=out["parameters"])
    secs = sum(d["ms_per_step"] * (4*8*10*24*48 if k.startswith("0") else 4*13*64*80)
               for k, d in measures.items())/1000
    return dict(measures=measures, projected_serial_upper_seconds=round(secs),
                peak_mib=round(torch.cuda.max_memory_allocated()/1024**2, 2))


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("mode", choices=("cpu", "gpu", "speed"))
    cli.add_argument("output", type=Path)
    cli.add_argument("revision")
    opts = cli.parse_args()
    device = "cpu" if opts.mode == "cpu" else "cuda"
    check(os.environ.get("CUDA_VISIBLE_DEVICES") in (("",) if device == "cpu" else ("0", "1")),
          "mask")
    conf(device)
    dest = opts.output
    dest.mkdir(mode=0o700)
    start = time.monotonic()
    info = dict(mode=opts.mode, device=device, code=opts.revision, start=date(), formal_data=False)
    with TemporaryDirectory(dir=dest) as temp:
        if opts.mode in ("cpu", "gpu"):
            info["ops"] = reference(device)
            info["net"] = architecture(device)
        if opts.mode == "cpu":
            info["chain"] = packages(Path(temp))
        if opts.mode == "speed":
            info["speed"] = pressure(Path(temp), device)
    info.update(finished=date(), seconds=round(time.monotonic()-start, 4), success=True)
    print("passed", record(dest/"receipt.json", info), flush=True)


if __name__ == "__main__":
    main()
