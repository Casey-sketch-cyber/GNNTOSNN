"""03d。独立复算、种子 100 及符合条件才解锁的 101。"""

import argparse
from pathlib import Path

import torch

import static_bias_io as io
from attribution_io import CASES, finish, output, read, start
from if_threshold import graph_hash, prepare_inputs
from static_bias_reference import check

from gnn2snn.convert.attribution import LAST
from gnn2snn.convert.diagnosis import trace
from gnn2snn.convert.intervene import observe
from gnn2snn.convert.pool_threshold import PoolErrors
from gnn2snn.convert.static_bias import BASES, calibrate, evaluate
from gnn2snn.metrics import output_error
from gnn2snn.stage0 import require_clean
from gnn2snn.stage1 import batch_of
from gnn2snn.teachers.state import revision, sha256


def independent(args):
    cell = io.CHECKS[args.index]
    out = args.out / f"check-{args.index}.json"
    start(out)
    model, train, row, cal, selected, batches = prepare_inputs(args, cell, 41)
    sources, node, pool = io.source(cell, 41)
    ids = cal[0]
    b = batch_of(train, ids, "cpu", torch.double)
    prev = read(io.POOL / out.name)
    if (prev["cal_graph_sha256"] != graph_hash(b)
            or prev["input_sha256"] != row["input_sha256"]):
        raise ValueError("独立重算使用的训练图不符")
    bases = io.inputs(args.node, args.pool, cell, 41, 0, node[0], pool["rows"][0],
                      "cpu", double=True)
    group_check = {}
    plans, _ = calibrate(model, b, ids, bases, cpu_check=group_check)
    metrics = evaluate(model, b, ids, batches, bases, plans)
    expected = check(model.state_dict(), row["model"], train, ids, selected, bases)
    checks, gaps = {}, []
    if plans.keys() != expected.keys():
        raise ValueError("独立实现版本不齐")
    for k, plan in plans.items():
        x = metrics[k]["error"]
        y = expected[k]["error"]
        diff = io.max_difference(plan, expected[k])
        checks[k] = dict(**diff, actual=x, independent=y, error=abs(x-y))
        gaps.extend([diff["offset"], diff["beta"], abs(x-y)])
    sig = io.freeze(out.with_suffix(".pt"), plans)
    row.update(spec=io.PLAN, sources=sources, c=0, cal_graph_sha256=graph_hash(b),
               supplement=io.SUPPLEMENT, group_check=group_check,
               checks=checks, max_difference=max(gaps), locked=sig)
    finish(out, row)
    if any(not 0 <= x <= 1e-10 for x in gaps):
        raise ValueError("独立检查未通过")
    print(cell, len(checks), "版，最大绝对差", max(gaps), flush=True)


def replay(model, b, batches, bases, confirm):
    """100 只补报 03b 重放差。101 在本批重新计算所有逐通道无 β 读数。"""
    values = {}
    pooled = None
    for name in BASES if confirm else ("node",):
        plan = bases[name]
        theta = plan.tables["channel"]
        targets, outputs = [], []
        observer = None
        if confirm and name == "node" and model.cfg.model == "gin":
            _, teacher = trace(model, b)
            _, simulated = observe(model, b, theta, "A")
            observer = PoolErrors("gin", b, teacher, simulated)
        for _, sample in batches:
            ref, acts = trace(model, sample)
            z, actual = observe(model, sample, theta, "A", capture=observer is not None)
            if observer is not None:
                observer(sample, acts, actual)
            targets.append(ref)
            outputs.append(z+plan.offsets["A", "channel"])
        if observer is not None:
            pooled = observer.report()[LAST]["corrected"]
        values[name] = output_error(torch.cat(targets), torch.cat(outputs))
    return values, pooled


def compare_cpu(root, cell, plans, metrics):
    path = root / f"check-{io.CHECKS.index(cell)}.json"
    r = read(path)
    cpu = io.restore(path.with_suffix(".pt"), r["locked"], "cpu")
    return {k: dict(**io.max_difference(dict(beta={n: v.cpu() for n, v in p["beta"].items()},
                                          offset=p["offset"].cpu()), cpu[k]),
                    error=abs(metrics[k]["error"]-r["checks"][k]["actual"]))
            for k, p in plans.items()}


def teacher(args, prior):
    cell, seed = CASES[args.index]
    model, train, row, cal, _, batches = prepare_inputs(args, cell, seed)
    sources, node, pool = io.source(cell, seed)
    row.update(spec=io.PLAN, sources=sources, rows=[])
    if any(row[k] != pool[k] for k in io.node.SCOPE):
        raise ValueError("与已登记的环境不符")
    if prior is None:
        if row["input_sha256"] != pool["input_sha256"]:
            raise ValueError("种子 100 的输入与 03c 不一致")
    else:
        row["prior_sha256"] = sha256(output(args.out, "100", cell, seed))
    dest = output(args.out, args.phase, cell, seed)
    start(dest)
    for c, ids in enumerate(cal):
        b = batch_of(train, ids, args.device, torch.float)
        ref = pool["rows"][c]
        if ref["cal_graph_sha256"] != graph_hash(b):
            raise ValueError("校准图与 03c 不符")
        bases = io.inputs(args.node, args.pool, cell, seed, c, node[c], ref, args.device)
        table = args.out / "tables" / cell / f"seed{seed}" / f"c{c}.pt"
        files = dict(node=node[c]["locked"]["file_sha256"], pool=ref["locked"]["file_sha256"])
        item = dict(c=c, files=files, q=ref["q"], bounds=ref["bounds"], cpu_gap=None,
                    cal_graph_sha256=graph_hash(b), replay=None, replay_difference=None)
        if prior is None:
            plans, cal_err = calibrate(model, b, ids, bases)
            old_cal, base = io.old_metrics(ref)
            current, _ = replay(model, b, batches, bases, False)
            pooled = ref["pooled"]["node"][LAST]["corrected"] if row["model"] == "gin" else None
            item.update(locked=io.freeze(table, plans), cal={**old_cal, **cal_err}, base=base,
                        node_last_corrected=pooled, replay=current["node"],
                        replay_difference=abs(current["node"]-base["node"]))
        else:
            before = prior["rows"][c]
            plans = io.restore(table, before["locked"], args.device)
            baseline, pooled = replay(model, b, batches, bases, True)
            item.update(locked=before["locked"], cal=before["cal"], base=baseline,
                        node_last_corrected=pooled)
        item["metrics"] = evaluate(model, b, ids, batches, bases, plans)
        if prior is None and cell in io.CHECKS and seed == 41 and c == 0:
            item["cpu_gap"] = compare_cpu(args.out, cell, plans, item["metrics"])
        row["rows"].append(item)
        print(cell, seed, c, args.phase, "完成", flush=True)
    io.verify(row, row["commit"], args.phase, cell, seed, prior)
    finish(dest, row)


@torch.no_grad()
def run(args):
    if args.phase not in ("100", "101", "check-gin"):
        raise ValueError("只允许训练图")
    require_clean()
    if len({p.resolve() for p in (args.node, args.pool, args.out)}) != 3:
        raise ValueError("不得共用输出目录")
    if args.phase == "check-gin":
        if args.device != "cpu" or not 0 <= args.index < len(io.CHECKS):
            raise ValueError("三份独立检查只能在 CPU 运行")
        return independent(args)
    if args.device != "cuda" or not 0 <= args.index < len(CASES):
        raise ValueError("只接受登记的 GPU 和教师编号")
    prior = None
    if args.phase == "100":
        io.prerequisites(args.out, revision())
    else:
        prior = io.release(args.out, revision(), args.published)[args.index]
    teacher(args, prior)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("phase", choices=("check-gin", "100", "101"))
    for name in ("data", "teachers", "stage", "node", "pool", "out"):
        cli.add_argument(name, type=Path)
    cli.add_argument("index", type=int)
    cli.add_argument("--device", choices=("cuda", "cpu"), default="cpu")
    cli.add_argument("--published", type=Path)
    run(cli.parse_args())
