"""任务 03c。唯一入口只接受双精度训练图核验、种子 100 与有条件的 101。"""

import argparse
from pathlib import Path

import torch

import if_threshold_io as prev
from attribution_io import CASES, finish, output, start
from if_threshold import graph_hash, prepare_inputs, run_plan
from pool_threshold_io import (CHECKS, PLAN, base_record, old_state, prefix_matches,
                               prerequisites, release, verify_row)
from pool_threshold_reference import pooled_check
from gnn2snn.convert.attribution import GROUPS, prepare
from gnn2snn.convert.if_threshold import fit_thresholds
from gnn2snn.convert.pool_threshold import calibrate_pool, readout
from gnn2snn.stage0 import require_clean
from gnn2snn.stage1 import batch_of
from gnn2snn.teachers.state import revision, sha256


def independent(args):
    cell = CHECKS[args.index]
    out = args.out / f"check-{args.index}.json"
    start(out)
    model, train, row, cal, ids, batches = prepare_inputs(args, cell, 41)
    b = batch_of(train, cal[0], "cpu", torch.double)
    old = prepare(model, b, cal[0], 0, prev.MODES)
    node, node_ks, _ = fit_thresholds(model, b, cal[0], 0, old)
    plan, ks, _ = calibrate_pool(model, b, cal[0], 0, old)
    prefix_matches(row["model"], plan, ks, prev.pack(old, node, node_ks))
    print(cell, "主实现和未改前缀核对完成", flush=True)
    theta, keys, expected = pooled_check(model.state_dict(), row["model"], train, cal[0], ids)

    def same(left, right):
        return (set(left) == set(right) == set(GROUPS) and
                all(set(left[g]) == set(right[g]) and all(
                    torch.equal(v, right[g][k]) for k, v in left[g].items()) for g in GROUPS))

    metrics = run_plan(model, batches, plan)
    actual = {g: metrics[g]["error"] for g in GROUPS}
    delta = max(abs(actual[g]-expected[g]) for g in GROUPS)
    row.update(spec=PLAN, c=0, equal_k=same(ks, keys), equal_theta=same(plan.tables, theta),
               prefix=True, cal_graph_sha256=graph_hash(b), independent=expected,
               actual=actual, max_difference=delta)
    finish(out, row)
    if not row["equal_k"] or not row["equal_theta"] or not 0 <= delta <= 1e-10:
        raise ValueError("独立复算未通过")
    print(cell, "通过", delta, flush=True)


def run_teacher(args, prior):
    cell, seed = CASES[args.index]
    model, train, row, cal, _, batches = prepare_inputs(args, cell, seed)
    h, source = base_record(cell, seed)
    row.update(spec=PLAN, node_sha256=h, rows=[])
    if (any(row[k] != source[k] for k in prev.SCOPE)
            or (prior is None and row["input_sha256"] != source["input_sha256"])):
        raise ValueError("与 03b 的输入不符")
    if prior is not None:
        row["prior_sha256"] = sha256(output(args.out, "100", cell, seed))
    out = output(args.out, args.phase, cell, seed)
    start(out)
    for c, subset in enumerate(cal):
        b = batch_of(train, subset, args.device, torch.float)
        meta = source["rows"][c]
        if graph_hash(b) != meta["cal_graph_sha256"]:
            raise ValueError("与 03b 的校准图不符")
        location = Path("tables") / cell / f"seed{seed}" / f"c{c}.pt"
        old, node, locked = old_state(args.node / location, meta, args.device)
        if prior is None:
            plan, ks, scores = calibrate_pool(model, b, subset, c, old, locked)
            prefix_matches(row["model"], plan, ks, locked)
            signature = prev.freeze(args.out / location, prev.pack(old, plan, ks))
            item = dict(c=c, q=old.q, bounds=old.bounds.tolist(), prefix=True, locked=signature,
                        cal_graph_sha256=graph_hash(b), old=meta["old"], node=meta["new"],
                        cal_error=dict(old=meta["cal_error"]["old"], node=meta["cal_error"]["new"],
                                       new=scores), replayed={}, replay_difference={})
        else:
            before = prior["rows"][c]
            _, plan = prev.restore(args.out / location, before, args.device)
            item = {k: before[k] for k in ("c", "q", "bounds", "prefix", "locked",
                                          "cal_graph_sha256", "cal_error")}
            item.update(replayed=None, replay_difference=None)
        item["pooled"] = {}
        for name, variant in (("old", old), ("node", node), ("new", plan)):
            replay = prior is None and name != "new"
            metrics, item["pooled"][name] = readout(model, b, batches, variant, channel_only=replay)
            if replay:
                x = metrics["channel"]["error"]
                item["replayed"][name] = x
                item["replay_difference"][name] = abs(x-item[name]["channel"]["error"])
            else:
                item[name] = metrics
        row["rows"].append(item)
        print(cell, seed, c, args.phase, "完成", flush=True)
    verify_row(row, row["commit"], args.phase, cell, seed, prior)
    finish(out, row)


@torch.no_grad()
def run(args):
    if args.phase not in ("check-gin", "100", "101"):
        raise ValueError("仅允许训练图")
    require_clean()
    if args.phase == "check-gin":
        if args.device != "cpu" or not 0 <= args.index < len(CHECKS):
            raise ValueError("仅允许三份 CPU 双精度核验")
        independent(args)
        return
    if args.device != "cuda" or not 0 <= args.index < len(CASES):
        raise ValueError("只允许已登记 GPU 和编号")
    if args.node.resolve() == args.out.resolve():
        raise ValueError("不得与 03b 共用输出目录")
    prior = None
    if args.phase == "101":
        prior = release(args.out, revision(), args.published)[args.index]
    else:
        prerequisites(args.out, revision())
    run_teacher(args, prior)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("check-gin", "100", "101"))
    for name in ("data", "teachers", "stage", "node", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("index", type=int)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument("--published", type=Path)
    run(cli.parse_args())
