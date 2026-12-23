"""任务 03a。独立复核 → 训练调试 → 由完整调试记录决定验证范围。"""

import argparse
import math
from pathlib import Path

import torch

from attribution_io import (CASES, C2_CASES, allowed, dataset, finish, original, output,
                            prerequisites, previous_c2, snapshot, start)
from attribution_reference import gin_check, plus_explicit
from gnn2snn.attribution_gate import requested
from gnn2snn.convert.attribution import GROUPS, LAST, measure, prepare
from gnn2snn.convert.diagnosis import trace
from gnn2snn.convert.intervene import observe
from gnn2snn.metrics import output_error
from gnn2snn.stage0 import require_clean
from gnn2snn.stage1 import batch_of, digest, indices
from gnn2snn.teachers.state import revision


def compare(value, expected, tolerance=1e-3):
    if (expected <= 0 or not math.isfinite(value)
            or abs(value - expected) / expected > tolerance):
        raise ValueError(f"原 A 复现失败：{value!r}，原记录 {expected!r}")
    return abs(value - expected) / expected


def independent(args):
    plus = args.phase == "check-plus"
    if args.device != "cpu":
        raise ValueError("独立复核只用 CPU")
    cell, seed = ("cifar10-sp/gin_plus", 3) if plus else ("mnist-sp/gin", 41)
    model, row = snapshot(args, cell, seed, torch.double)
    out = args.out / (args.phase + ".json")
    start(out)
    row.update(phase=args.phase, validation=plus)
    if plus:
        ds = dataset(args, row, "val", validation=True)
        ids = torch.arange(64)
        batch = batch_of(ds, ids, "cpu", torch.double)
        y, z = plus_explicit(model.state_dict(), batch, 1024)
        ref = previous_c2("gin_plus", 3)
        e = output_error(y, z)
        row.update(count=64, steps=1024, indices_sha256=digest(ids), error=e,
                   reference=ref, max_difference=abs(e-ref))
        tol = 1e-12
    else:
        ds = dataset(args, row, "train")
        cal, ids = indices(len(ds))
        q, reference = gin_check(model.state_dict(), ds, cal[0], ids)
        modes = dict.fromkeys("ABCQL", GROUPS)
        cal_batch = batch_of(ds, cal[0], "cpu", torch.double)
        plan = prepare(model, cal_batch, cal[0], 0, modes)
        if plan.q != q:
            raise ValueError("独立复算 q 不一致")
        batches = ((i, batch_of(ds, i, "cpu", torch.double, True)) for i in ids.split(128))
        methods = measure(model, batches, "train", plan, modes)
        actual = {}
        for m, groups in methods.items():
            for g, result in groups.items():
                actual[f"{m}.{g}"] = result["error"]
                if m in ("A", "L"):
                    actual[f"{m}.{g}.last"] = result["layers"][LAST]["error"]
        if actual.keys() != reference.keys():
            raise ValueError("独立核验范围不符")
        row.update(count=len(ids), steps=4, indices_sha256=digest(ids),
                   calibration_sha256=digest(cal[0]), q=q, c=0, actual=actual, reference=reference,
                   max_difference=max(abs(actual[k]-reference[k]) for k in actual))
        tol = 1e-10
    finish(out, row)
    if not 0 <= row["max_difference"] <= tol:
        raise ValueError("独立核验没过，先排错")
    print(args.phase, row["max_difference"], flush=True)


def t4(args, enabled):
    cell, seed = CASES[args.index]
    modes = requested(cell, enabled)
    if not modes:
        raise ValueError("该组合没获准验证")
    val = args.phase == "validation"
    model, info = snapshot(args, cell, seed, torch.float)
    train = dataset(args, info, "train")
    cal, dev = indices(len(train))
    ds = dataset(args, info, "val", validation=True) if val else train
    ids = torch.arange(len(ds)) if val else dev
    if len(ids) != (5000 if val else 1000):
        raise ValueError("划分大小不符")
    previous = {}
    if val:
        previous = {r["c"]: r for r in original(cell)["rows"] if r["seed"] == seed and not r["double"]}
    out = output(args.out, args.phase, cell, seed)
    start(out)
    info.update(phase=args.phase, validation=val, steps=4, count=len(ids), batch_size=512,
                indices_sha256=digest(ids), calibration_sha256=[digest(i) for i in cal], rows=[])
    split = "val" if val else "train"
    batches = [(i, batch_of(ds, i, args.device, torch.float, True)) for i in ids.split(512)]
    plans = []
    for c, subset in enumerate(cal):
        b = batch_of(train, subset, args.device, torch.float)
        plan = prepare(model, b, subset, c, modes)
        plans.append(plan)
        a = measure(model, batches, split, plan, {"A": modes["A"]})
        row = dict(c=c, q=plan.q, bounds=plan.bounds.tolist(), methods=a)
        if val:
            if row["bounds"] != previous[c]["bounds"]:
                raise ValueError("旧分组边界不一致")
            row["relative_differences"] = {}
            for g in modes["A"]:
                old = previous[c]["methods"][g]["4"]
                if old["q"] != plan.q:
                    raise ValueError("校准 q 未复现")
                row["relative_differences"][g] = compare(a["A"][g]["error"], old["error"])
        info["rows"].append(row)
    for c, plan in enumerate(plans):
        others = {k: v for k, v in modes.items() if k != "A"}
        results = measure(model, batches, split, plan, others)
        info["rows"][c]["methods"].update(results)
        print(cell, seed, c, args.phase, "完成", flush=True)
    finish(out, info)


def c2(args, enabled):
    name, seed = C2_CASES[args.index]
    cell = f"cifar10-sp/{name}"
    model, row = snapshot(args, cell, seed, torch.double)
    out = output(args.out, args.phase, cell, seed)
    val = args.phase == "c2-validation"
    if not enabled:
        raise ValueError("没有获准的 C2 读数")
    ds = dataset(args, row, "val" if val else "train", validation=val)
    ids = torch.arange(64) if val else indices(len(ds))[1][:64]
    batch = batch_of(ds, ids, args.device, torch.double)
    start(out)
    row.update(phase=args.phase, validation=val, count=64, indices_sha256=digest(ids), layers={})
    ref, values = trace(model, batch)
    theta = {}
    for key, v in values.items():
        peak = v.amax(0)
        theta[key] = torch.where(peak > 0, peak, .001)

    def check_a(z, events):
        row["A1024"] = output_error(ref, z)
        if val:
            row["relative_difference"] = compare(row["A1024"], previous_c2(name, seed))
        for k, (early, late) in events.items():
            v = values[k]
            rms = v.square().mean().sqrt().item()
            row["layers"][k] = dict(max_to_rms=v.max().item()/rms if rms else None,
                                    early=early.double().mean().item(), late=late.double().mean().item())

    steps = 4096 if "long" in enabled else 1024
    z, _ = observe(model, batch, theta, "A", steps, capture=False, monitor={1024: check_a})
    if "long" in enabled:
        row["A4096"] = output_error(ref, z)
    if "late" in enabled:
        b, _ = observe(model, batch, theta, "B", 1024, capture=False)
        row["B1024"] = output_error(ref, b)
    finish(out, row)
    print(args.phase, cell, seed, {k: row.get(k) for k in ("A1024", "A4096", "B1024")}, flush=True)


@torch.no_grad()
def run(args):
    require_clean()
    if args.phase in ("check-plus", "check-gin"):
        independent(args)
        return
    is_c2 = args.phase.startswith("c2-")
    if args.index is None or not 0 <= args.index < len(C2_CASES if is_c2 else CASES):
        raise ValueError("需提供范围内的组合编号")
    commit = revision()
    prerequisites(args.out, commit)
    if args.phase.endswith("validation"):
        enabled = allowed(args.out, commit, is_c2)
    elif args.phase in ("debug", "c2-debug"):
        enabled = ("long", "late") if is_c2 else None
    else:
        raise ValueError(args.phase)
    (c2 if is_c2 else t4)(args, enabled)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("check-gin", "check-plus", "debug", "c2-debug",
                                          "validation", "c2-validation"))
    for name in ("data", "teachers", "stage", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("index", type=int, nargs="?")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    run(parser.parse_args())
