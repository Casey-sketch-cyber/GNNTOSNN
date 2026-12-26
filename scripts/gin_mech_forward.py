"""04f 封存后的同权重核验。只用训练图的输入，不读标签、不选优。"""
from functools import partial
import math
import os
from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch

from batch_packed import gather
import direct_guard as guard
from direct_export import read
from gin_fair import EVIDENCE
from gin_inputs import DATASET, SIZES
from gin_learn import folders
from gin_mech_probe import WINDOW
from gin_mech_run import NAME, registry, verify_anchors
from gin_mech_quarantine import inventory, audit_sources
from gin_mech_gate import FAILED
from gin_mechanism import Case, Static, Steps, build, cases
from gnn2snn.graphs import load_split
from gnn2snn.graphs.datasets import features
from gnn2snn.teachers.state import sha256, versions

RUN = "5b1bd46bd3f497c6e7081a92571782687949e506"
LOCK = "0810b13a16b89bd044831cf94dc848b84da006cd"
PLAN = Path("tasks/04f-forward-audit.md")
OUTPUT = "gnntosnn-04f-forward.json"


def inputs(ds, size, count=WINDOW):
    """按原训练集的行号构批。PyG 存储含标签，不经会提取标签的 __getitem__。"""
    nodes, edges = ds.slices["x"], ds.slices["edge_index"]
    if (ds._indices is not None or not torch.equal(nodes, ds.slices["pos"])
            or len(nodes) != len(edges) or len(nodes) <= count or count % size):
        raise ValueError("训练图边界或批量不符")
    data = ds._data
    for start in range(0, count, size):
        ids = torch.arange(start, start+size)
        xi, offsets, owner = gather(nodes, ids)
        ei, _, graph = gather(edges, ids)
        fields = SimpleNamespace(x=data.x[xi], pos=data.pos[xi])
        edge = data.edge_index.index_select(1, ei).long()
        edge += offsets.index_select(0, graph)
        yield SimpleNamespace(x=features(fields, DATASET), edge_index=edge,
                              batch=owner, num_graphs=size)


def accumulate(table, name, x, y, z, theta):
    """比较的基准输入始终用九档侧的 x，距离在双精度下计算。"""
    if (x.shape != y.shape or y.shape != z.shape or x.dtype != y.dtype or y.dtype != z.dtype
            or any(not u.isfinite().all() for u in (x, y, z))):
        raise ValueError("激活的形状、类型或有限性有误")
    row = table.setdefault(name, dict(n=0, unequal=0, max_abs=0., boundary=None))
    row["n"] += y.numel()
    mask = y != z
    if mask.any():
        row["unequal"] += int(mask.sum())
        row["max_abs"] = max(row["max_abs"], float((y-z).abs().max()))
        q = x[mask].double() * (8 / theta)
        dist = (q - q.round().clamp(1, 8)).abs()
        prior = row["boundary"]
        lo = min(float(dist.min()), prior["min_bins"] if prior else math.inf)
        hi = max(float(dist.max()), prior["max_bins"] if prior else 0.)
        row["boundary"] = dict(min_bins=lo, max_bins=hi, min_x=lo*theta/8, max_x=hi*theta/8)


def comparison(table):
    return dict(first=next((k for k, row in table.items() if row["unequal"]), None),
                order=list(table), layers=table)


def paired_models(case, state, dtype):
    models = []
    for variant in ("grid", "rate"):
        other = Case(case.family, variant, case.seed)
        model = build(other, other.config())
        model.load_state_dict(state, strict=True)
        models.append(model.eval().to(dtype=dtype))
    return models


@torch.no_grad()
def measure(case, state, batches, dtype, count=WINDOW):
    grid, rate = paired_models(case, state, dtype)
    theta = case.params.threshold
    direct = Steps(8, theta, "IF").eval().to(dtype=dtype)
    same, cascade, varying, cached = {}, {}, {}, {}
    handles = []

    def static(name, mod, args, y):
        if name in cached or mod.variant != "grid" or mod.threshold != theta:
            raise ValueError("九档激活重复或定义有误")
        x, = args
        direct.node.reset()
        accumulate(same, name, x, y, direct(x).mean(0), theta)
        cached[name] = x, y

    def spike(name, mod, args, y):
        u, = args
        if (not cached or next(iter(cached)) != name or mod.steps != 8
                or mod.node.v_threshold != theta or u.ndim not in (2, 3)
                or (u.ndim == 3 and len(u) != 8) or not u.isfinite().all()
                or y.ndim != 3 or len(y) != 8 or not torch.equal(y, y[:1].expand_as(y))):
            raise ValueError("执行顺序、IF 输入或回灌输出有误")
        # build 已先注册回灌钩子，必须在它之后拿到各时刻相同的值。
        varying.setdefault(name, [])
        varying[name].append(u.ndim == 3 and not torch.equal(u, u[:1].expand_as(u)))
        x, reference = cached.pop(name)
        accumulate(cascade, name, x, reference, y.mean(0), theta)

    for model, kind, capture in ((grid, Static, static), (rate, Steps, spike)):
        for name, mod in model.named_modules():
            if isinstance(mod, kind):
                handles.append(mod.register_forward_hook(partial(capture, name)))
    n = changed = 0
    power = maximum = 0.
    sites = 8 if case.family == "gin" else 21
    batch_size = case.config().batch_size
    try:
        for batch in batches:
            data = SimpleNamespace(**{**vars(batch), "x": batch.x.to(dtype)})
            a = grid(data)
            if len(cached) != sites or list(cached) != list(same):
                raise ValueError("激活遍历不全或层序变化")
            b = rate(data)
            if (cached or a.shape != b.shape or a.shape != (batch_size, 10)
                    or a.dtype != dtype or b.dtype != dtype):
                raise ValueError("输出或激活覆盖不符")
            diff = a.double() - b.double()
            if not diff.isfinite().all():
                raise ValueError("分数差非有限")
            maximum = max(maximum, float(diff.abs().max()))
            power += float(diff.square().sum())
            changed += int((a.argmax(-1) != b.argmax(-1)).sum())
            n += len(a)
    finally:
        for handle in handles:
            handle.remove()
    if n != count or len(same) != sites or len(cascade) != sites:
        raise ValueError("前向核验未覆盖固定范围")
    return dict(same=comparison(same), cascade=comparison(cascade),
                varying_input_batches=varying, graphs=n, max_abs=maximum,
                rms=math.sqrt(power/(n*10)), different_predictions=changed)


def differs(check):
    return (check["same"]["first"] is not None or check["cascade"]["first"] is not None
            or check["max_abs"] > 0)

def checked_weight(root, case, digest):
    path = folders(root, case)[0] / "best.pt"
    if path.resolve(strict=True) != path or sha256(path) != digest:
        raise ValueError("前向核验权重哈希不符")
    return path


def bound(root, meta, *, head=None):
    seal = root / "seal.json"
    if not seal.is_file() or seal.is_symlink():
        raise ValueError("须先封存 04f")
    verify_anchors(root, meta)
    manifest, items = inventory(root, meta)
    if (not head or read(seal) != dict(manifest, archive_commit=head)
            or len(items) != 192 or meta["commit"] != RUN or set(manifest["quarantine"]) != {FAILED}):
        raise ValueError("封存与清单不符")
    hashes = {}
    for c in cases():
        if c.variant in ("grid", "rate"):
            if c.key in manifest["quarantine"] or manifest["files"][c.key]["status"] != "verified":
                raise ValueError("前向核验不能使用被隔离的权重")
            digest = items[c.key][1]["weights_sha256"]
            checked_weight(root, c, digest)
            hashes[c.key] = digest
    if len(hashes) != 22:
        raise ValueError("需包含全部 22 份")
    return dict(weights=hashes, registration=sha256(root / "registration.json"),
                anchors=sha256(root / "anchors.json"), seal=sha256(seal))


def sources(base):
    head = audit_sources()
    subprocess.run(["git", "merge-base", "--is-ancestor", LOCK, head], check=True)
    subprocess.run(["git", "diff", "--exit-code", "--quiet", LOCK, "--", str(PLAN)], check=True)
    root, meta = registry(base, RUN)
    proof = bound(root, meta, head=head)
    data = base / "cache/gnntosnn-stage0/graphs"
    path = data / "CIFAR10/processed/train_data.pt"
    digest = sha256(path)
    evidence = [row for row in read(EVIDENCE)["splits"] if row["split"] == "train"]
    if (path.resolve(strict=True) != path or {r["batch"] for r in evidence} != {16, 128}
            or {r["file"] for r in evidence} != {digest}):
        raise ValueError("训练文件与逐批核验记录不同")
    return dict(commit=head, plan_commit=LOCK, plan=sha256(PLAN), training_commit=RUN,
                versions=versions(), training_input=digest, **proof)


def main():
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "" or torch.cuda.is_available():
        raise RuntimeError("仅允许 CPU")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    guard.thread_counts()
    base = guard.personal_dir()
    target = base / OUTPUT
    if target.exists() or target.is_symlink():
        raise FileExistsError("前向核验已有产物")
    proof = sources(base)
    data = base / "cache/gnntosnn-stage0/graphs"
    ds = load_split(data, DATASET, "train", raw=True)
    if len(ds.slices["x"]) != SIZES["train"]+1:
        raise ValueError("训练图数量有误")
    batches = {n: list(inputs(ds, n)) for n in (16, 128)}
    del ds
    records = {}
    for c in cases():
        if c.key not in proof["weights"]:
            continue
        size, theta = c.config().batch_size, c.params.threshold
        if (size, theta) != ((128, 4.) if c.family == "gin" else (16, 2.)):
            raise ValueError("批量或阈值有误")
        path = checked_weight(base / NAME, c, proof["weights"][c.key])
        state = torch.load(path, weights_only=True, map_location="cpu")
        single = measure(c, state, batches[size], torch.float32)
        double = measure(c, state, batches[size], torch.float64) if differs(single) else None
        records[c.key] = dict(batch_size=size, theta=theta, fp32=single, fp64=double)
        print("checked", c.key, flush=True)
    if proof != sources(base) or set(records) != set(proof["weights"]):
        raise ValueError("核验前后原始封存或来源发生变化")
    guard.write_record(target, dict(**proof, threads=1, graphs=WINDOW, records=records))
    print("saved", len(records), sha256(target), flush=True)


if __name__ == "__main__":
    main()
