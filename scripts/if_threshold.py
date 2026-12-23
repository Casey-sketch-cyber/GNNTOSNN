"""03b 只允许双精度核验、训练图 100 和受限的训练图 101。"""

import argparse
from pathlib import Path

import torch

from attribution_io import CASES, dataset, finish, output, read, snapshot, start
from if_threshold_io import (MODES, OLD, PLAN, check_error, fingerprint, freeze, history,
                             pack, partition, prerequisite, release, restore)
from if_threshold_reference import independent_check
from gnn2snn.convert.attribution import GROUPS, measure, prepare
from gnn2snn.convert.if_threshold import fit_thresholds
from gnn2snn.stage0 import require_clean
from gnn2snn.stage1 import batch_of, digest
from gnn2snn.teachers.state import revision, sha256


def prepare_inputs(args, cell, seed):
    check = args.phase == "check-gin"
    dtype = torch.double if check else torch.float
    model, row = snapshot(args, cell, seed, dtype)
    train = dataset(args, row, "train")
    cal, ids = partition(row["config"]["dataset"], len(train), args.phase)
    size = 128 if check else 512
    row.update(spec=PLAN, phase=args.phase, validation=False, steps=4, count=len(ids),
               batch_size=size, indices_sha256=digest(ids),
               calibration_sha256=[digest(i) for i in (cal[:1] if check else cal)])
    batches = [(i, batch_of(train, i, args.device, dtype, True)) for i in ids.split(size)]
    row["input_sha256"] = [graph_hash(b) for _, b in batches]
    return model, train, row, cal, ids, batches


def graph_hash(batch):
    return fingerprint({k: batch[k] for k in ("x", "edge_index", "ptr")})


def run_plan(model, batches, plan):
    return measure(model, batches, "train", plan, MODES)["A"]


def independent(args):
    out = args.out / "check-gin.json"
    start(out)
    model, train, row, cal, ids, batches = prepare_inputs(args, "mnist-sp/gin", 41)
    subset = cal[0]
    b = batch_of(train, subset, "cpu", torch.double)
    old = prepare(model, b, subset, 0, MODES)
    new, levels, _ = fit_thresholds(model, b, subset, 0, old)
    print("双精度主实现完成", flush=True)
    theta, chosen, reference = independent_check(model.state_dict(), train, subset, ids)
    print("独立逐前缀复算完成", flush=True)

    def same(left, right):
        return (set(left) == set(right) == set(GROUPS) and
                all(set(left[g]) == set(right[g]) and all(
                    torch.equal(v, right[g][k]) for k, v in left[g].items()) for g in GROUPS))

    row.update(c=0, q=old.q, equal_theta=same(new.tables, theta), equal_k=same(levels, chosen),
               reference=reference, cal_graph_sha256=graph_hash(b),
               previous_sha256=sha256(OLD / "check-gin.json"))
    for key, plan in (("old", old), ("new", new)):
        results = run_plan(model, batches, plan)
        row[key] = {g: results[g]["error"] for g in GROUPS}
    row["max_difference"] = check_error(row)
    finish(out, row)
    print("最大误差差值", prerequisite(args.out, row["commit"]), flush=True)


def run_teacher(args, prior):
    cell, seed = CASES[args.index]
    model, train, row, cal, _, batches = prepare_inputs(args, cell, seed)
    row["previous_sha256"], previous = history(row)
    row["rows"] = []
    out = output(args.out, args.phase, cell, seed)
    start(out)
    if prior:
        row["prior_sha256"] = sha256(output(args.out, "100", cell, seed))
    for c, subset in enumerate(cal):
        path = args.out / "tables" / cell / f"seed{seed}" / f"c{c}.pt"
        if prior:
            item = prior["rows"][c].copy()
            old, new = restore(path, item, args.device)
            item["old"] = run_plan(model, batches, old)
        else:
            b = batch_of(train, subset, args.device, torch.float)
            old = prepare(model, b, subset, c, MODES)
            if previous[c]["q"] != old.q or previous[c]["bounds"] != old.bounds.tolist():
                raise ValueError("旧版 q 或组界不符")
            new, levels, errors = fit_thresholds(model, b, subset, c, old)
            locked = freeze(path, pack(old, new, levels))
            item = dict(c=c, q=old.q, bounds=old.bounds.tolist(), cal_error=errors,
                        cal_graph_sha256=graph_hash(b), old=previous[c]["methods"]["A"],
                        locked=locked)
        item["new"] = run_plan(model, batches, new)
        row["rows"].append(item)
        print(cell, seed, c, args.phase, "完成", flush=True)
    finish(out, row)


@torch.no_grad()
def run(args):
    if args.phase not in ("check-gin", "100", "101"):
        raise ValueError("仅允许训练图")
    require_clean()
    if args.phase == "check-gin":
        if args.device != "cpu" or args.index is not None:
            raise ValueError("双精度核验仅在 CPU 执行固定教师")
        independent(args)
        return
    if args.index is None or not 0 <= args.index < len(CASES) or args.device != "cuda":
        raise ValueError("调试要求与 03a 一致的 GPU 和有效编号")
    prior = None
    if args.phase == "101":
        records = release(args.out, revision())
        # 另行发布种子 100 记录后，按已发布的逐份文件哈希复用服务器表。
        paths = [output(args.out, "100", *pair) for pair in CASES]
        if not args.published or read(args.published) != [sha256(p) for p in paths]:
            raise ValueError("尚未提供已发布的完整 100 清单")
        prior = records[args.index]
    else:
        prerequisite(args.out, revision())
    run_teacher(args, prior)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("check-gin", "100", "101"))
    for name in ("data", "teachers", "stage", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("index", type=int, nargs="?")
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument("--published", type=Path)
    run(cli.parse_args())
