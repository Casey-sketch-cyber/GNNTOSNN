"""03e 工作进程，仅由 receiver_queue 在带独占凭证的干净副本中启动。"""
from time import perf_counter

import torch

import if_threshold_io as node
from attribution_io import dataset, finish, output, read, snapshot, start
from if_threshold import graph_hash, prepare_inputs
from pool_threshold_io import base_record
from receiver_io import (PLAN, archive, freeze, metadata, precision_gap, restore, save_once,
                         source_table)
from receiver_reference import verify
from gnn2snn.convert.receiver_metrics import evaluate
from gnn2snn.convert.receiver_timing import calibrate, clock
from gnn2snn.receiver_gate import CASES, SETS
from gnn2snn.stage1 import batch_of, digest
from gnn2snn.teachers.state import sha256


@torch.no_grad()
def cpu_check(args, i, commit):
    path = args.out/f"check-{i}.json"
    start(path)
    begin = perf_counter()
    cell, seed = SETS[i], 41
    model, r = snapshot(args, cell, seed, torch.double)
    train = dataset(args, r, "train")
    cal, ids = node.partition(r["config"]["dataset"], len(train), "check-gin")
    # 与 03b 顺序及批大小完全相同，全程不构造 y。
    b = batch_of(train, cal[0], "cpu", torch.double)
    batches = [batch_of(train, it, "cpu", torch.double) for it in ids.split(128)]
    h, _ = base_record(cell, seed)
    r.update(spec=PLAN, phase=args.phase, validation=False, steps=4, count=len(ids), c=0,
             batch_size=128, indices_sha256=digest(ids), calibration_sha256=[digest(cal[0])],
             input_sha256=[graph_hash(x) for x in batches], cal_graph_sha256=graph_hash(b),
             node_sha256=h, cal_nodes=b.num_nodes, nodes=sum(x.num_nodes for x in batches))
    base, old = metadata(r, commit, args.phase, cell, seed)
    if r["cal_graph_sha256"] != old["cal_graph_sha256"] or b.num_graphs != 256:
        raise ValueError("CPU 校准图不符")
    item = base["rows"][0]
    theta, _ = source_table(args, cell, seed, item)
    plans, comparison = verify(model, b, batches, theta)
    locked = freeze(path.with_suffix(".pt"), plans, theta)
    r.update(comparison=comparison, source=item["locked"]["file_sha256"],
             locked=locked, seconds=perf_counter()-begin)
    finish(path, r)
    print("独立双精度核验完成", cell, flush=True)


def private_path(out, phase, cell, seed, c):
    return out/"pairs"/phase/cell/f"seed{seed}"/f"c{c}.pt"


@torch.no_grad()
def gpu_teacher(args, i, commit, checks, previous):
    cell, seed = CASES[i]
    phase, out = args.phase, args.out
    path = output(out, phase, cell, seed)
    start(path)
    begin = perf_counter()
    model, train, r, cal, _, batches = prepare_inputs(args, cell, seed)
    h, _ = base_record(cell, seed)
    r.update(spec=PLAN, node_sha256=h, rows=[], checks=checks, prior_sha256=None)
    base, _ = metadata(r, commit, phase, cell, seed)
    if previous is not None:
        r["prior_sha256"] = sha256(output(out, "100", cell, seed))
    if [len(ids) for ids, _ in batches] != [512, 488]:
        raise ValueError("评估分批不符")
    for c, item in enumerate(base["rows"]):
        table_path = out/"tables"/cell/f"seed{seed}"/f"c{c}.pt"
        theta, bias = source_table(args, cell, seed, item)
        rec = dict(c=c, q=item["q"], source=item["locked"]["file_sha256"], source_channel=item["locked"]["old"]["channel"],
                   cal_graph_sha256=item["cal_graph_sha256"], archive=None, cal=None, gap=None, offset_delta=None)
        if previous is None:
            if phase != "100":
                raise ValueError("禁止在确认批选择参数")
            b = batch_of(train, cal[c], "cuda", torch.float)
            if graph_hash(b) != item["cal_graph_sha256"] or b.num_graphs != 256:
                raise ValueError("校准图发生变化")
            plans, rec["cal"] = calibrate(model, b, theta)
            rec["locked"] = freeze(table_path, plans, theta)
            rec["archive"] = archive(item)
            rec["offset_delta"] = float((plans["A"]["offset"]-bias).abs().max())
        else:
            if phase != "101":
                raise ValueError("首批不可重放")
            rec["locked"] = previous["rows"][c]["locked"]
            plans = restore(table_path, rec["locked"], theta)
        result, paired = evaluate(model, batches, theta, plans, bias if phase == "100" else None)
        rec.update(result)
        if phase == "100" and seed == 41 and c == 0:
            rec["gap"] = precision_gap(out, cell, plans, theta, rec["arms"])
        rec["pairs_sha256"] = save_once(private_path(out, phase, cell, seed, c), paired)
        r["rows"].append(rec)
        print(phase, cell, seed, c, "完成", flush=True)
    clock(torch.device(args.device))
    r["seconds"] = perf_counter()-begin
    finish(path, r)
    return read(path)
