"""03f 执行。CPU 只核验，GPU 先全体锁表，再分类。"""
from time import perf_counter

import torch

from attribution_io import finish, output, read, snapshot, start
from if_threshold import graph_hash, prepare_inputs
from if_threshold_io import partition
from output_preflight import FeaturesOnly, preflight, train_file
from output_records import (CPU, PLAN, freeze, historical, metadata, pair_path, prerequisites,
                            previous, restore, table_path)
from output_seal import select, verify_private
from pool_threshold_io import base_record
from receiver_io import archive, save_once, source_table
from verify_output import verify
from gnn2snn.convert.output_metrics import evaluate
from gnn2snn.convert.output_search import ARMS
from gnn2snn.convert.receiver_timing import clock
from gnn2snn.output_gate import CASES, SETS
from gnn2snn.stage1 import batch_of, digest
from gnn2snn.teachers.state import sha256


@torch.no_grad()
def cpu_check(args, index, commit):
    if args.phase != CPU or args.device != "cpu":
        raise ValueError("双精度核验仅限 CPU")
    path = args.out/f"check-{index}.json"
    start(path)
    begin = perf_counter()
    cell, seed = SETS[index], 41
    model, r = snapshot(args, cell, seed, torch.double)
    name = r["config"]["dataset"]
    train = FeaturesOnly(args.data, name)
    cal, ids = partition(name, len(train), CPU)
    b = batch_of(train, cal[0], "cpu", torch.double)
    batches = [batch_of(train, i, "cpu", torch.double) for i in ids.split(128)]
    h, _ = base_record(cell, seed)
    r.update(spec=PLAN, phase=CPU, validation=False, steps=4, count=len(ids), c=0,
             batch_size=128, indices_sha256=digest(ids), calibration_sha256=[digest(cal[0])],
             input_sha256=[graph_hash(x) for x in batches], cal_graph_sha256=graph_hash(b),
             node_sha256=h)
    base, prior = metadata(r, commit, CPU, cell, seed)
    if r["cal_graph_sha256"] != prior["cal_graph_sha256"] or b.num_graphs != 256:
        raise ValueError("双精度校准图不符")
    item = base["rows"][0]
    theta, _ = source_table(args, cell, seed, item)

    def progress(arm, budget, seconds):
        print("核验", cell, arm, budget, round(seconds, 3), flush=True)

    plans, comparison = verify(model, b, batches, theta, progress)
    locked = freeze(path.with_suffix(".pt"), plans, theta)
    r.update(comparison=comparison, source=item["locked"]["file_sha256"],
             locked=locked, seconds=perf_counter()-begin)
    finish(path, r)
    print("核验完毕", cell, flush=True)


def differences(root, cell, plans, theta, arms):
    path = root/f"check-{SETS.index(cell)}.json"
    cpu = read(path)
    other = restore(path.with_suffix(".pt"), cpu["locked"], {k: x.cpu().double() for k, x in theta.items()})
    out = {}
    for a in ARMS:
        l, r = plans[a], other[a]
        values = arms[a]
        score = cpu["comparison"]["arms"][a]["scores"]
        out[a] = dict(choice_differences=sum(x != y for x, y in zip(l["choice"], r["choice"], strict=True)),
                      offset_max=float((l["offset"].cpu().double()-r["offset"]).abs().max()),
                      E=values["score"]["error"]-score["E"],
                      cE=values["score"]["centered_error"]-score["cE"], H=values["H"]-score["H"])
    return out


@torch.no_grad()
def classify(args, commit, checks, inputs, records, prior):
    from audit_output import validate_teacher

    phase, root = args.phase, args.out
    if phase not in ("100", "101") or (phase == "101") != (prior is not None):
        raise ValueError("分类批次或确认依据错误")
    seal_hash = sha256(root/"sealed.json")
    for index, ((cell, seed), selected) in enumerate(zip(CASES, records, strict=True)):
        path = output(root, phase, cell, seed)
        start(path)
        begin = perf_counter()
        if (sha256(root/"sealed.json") != seal_hash
                or sha256(train_file(args.data, cell.split("/")[0])) != inputs[cell]["train_sha256"]):
            raise ValueError("训练文件或参数封存被更换")
        model, _, r, _, _, batches = prepare_inputs(args, cell, seed)
        h, _ = base_record(cell, seed)
        r.update(spec=PLAN, node_sha256=h, rows=[], checks=checks, seal_sha256=seal_hash,
                 prior_sha256=sha256(output(root, "100", cell, seed)) if prior else None)
        base, _ = metadata(r, commit, phase, cell, seed)
        prev = previous(cell, seed)
        if [len(i) for i, _ in batches] != [512, 488] or r["input_sha256"] != inputs[cell]["input_sha256"]:
            raise ValueError("评测批次不符")
        for c, item in enumerate(base["rows"]):
            sel = selected["rows"][c]
            old = prev["rows"][c]
            theta, bias = source_table(args, cell, seed, item)
            plans = restore(table_path(root, cell, seed, c), sel["locked"], theta)
            rec = dict(c=c, locked=sel["locked"], source=sel["source"], gap=None,
                       cal_graph_sha256=sel["cal_graph_sha256"], archive=None, receiver=None,
                       receiver_lock=old["locked"]["file_sha256"])
            if phase == "100":
                rec.update(archive=archive(item), receiver=old["arms"]["A"]["score"])
                metrics, paired = evaluate(model, batches, theta, plans, old_offset=bias)
                if seed == 41 and c == 0:
                    rec["gap"] = differences(root, cell, plans, theta, metrics["arms"])
            else:
                m = historical(args, cell, seed, old, theta)
                metrics, paired = evaluate(model, batches, theta, plans, historical=m)
            rec.update(metrics)
            rec["pairs_sha256"] = save_once(pair_path(root, phase, cell, seed, c), paired)
            r["rows"].append(rec)
            print("完成分类", phase, cell, seed, c, flush=True)
        clock(torch.device(args.device))
        r["seconds"] = perf_counter()-begin
        finish(path, r)
        before = prior[index] if prior else None
        validate_teacher(read(path), commit, phase, cell, seed, checks, selected, before, inputs, root)


def execute(args, commit):
    from audit_output import durations, release

    if args.phase == CPU:
        if torch.cuda.is_available() or torch.get_num_threads() != 4:
            raise ValueError("独立复核必须隐藏 GPU 且使用 4 个线程")
        preflight(args, commit)
        for index in range(2):
            cpu_check(args, index, commit)
        prerequisites(args.out, commit)
        return {}
    checks = prerequisites(args.out, commit)
    durations(args.out, CPU, commit, [read(args.out/f"check-{i}.json") for i in range(2)])
    prior = None
    if args.phase == "101":
        prior = release(args.out, commit, args.publication)
    elif args.phase != "100" or args.publication:
        raise ValueError("超出评测范围")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name() != "NVIDIA RTX 6000D":
        raise ValueError("正式执行须为原型号单卡")
    torch.cuda.reset_peak_memory_stats()
    pre = preflight(args, commit)
    if args.phase == "100":
        select(args, commit, checks, pre)
    locked = verify_private(args, commit, checks)
    classify(args, commit, checks, pre["inputs"], locked, prior)
    return dict(peak_allocated=torch.cuda.max_memory_allocated(),
                peak_reserved=torch.cuda.max_memory_reserved())
