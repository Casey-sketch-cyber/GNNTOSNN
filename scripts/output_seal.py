"""03f 在首次分类前封存全部选择。确认阶段没有创建新锁表的分支。"""
from time import perf_counter

import torch

from attribution_io import finish, output, read, snapshot, start
from if_threshold import graph_hash
from output_preflight import FeaturesOnly, check_preflight
from output_records import (PLAN, check_cal, freeze, metadata, prerequisites, previous,
                            restore, table_path)
from if_threshold_io import partition
from pool_threshold_io import base_record
from receiver_io import source_table
from gnn2snn.convert.output_search import calibrate
from gnn2snn.output_gate import CASES
from gnn2snn.stage1 import batch_of, digest
from gnn2snn.teachers.state import sha256


@torch.no_grad()
def select(args, commit, checks, pre):
    if args.phase != "100" or checks != prerequisites(args.out, commit):
        raise ValueError("只有通过 CPU 核验后的首批可选档")
    for cell, seed in CASES:
        path = output(args.out, "selection", cell, seed)
        start(path)
        begin = perf_counter()
        model, r = snapshot(args, cell, seed, torch.float)
        name = cell.split("/")[0]
        train = FeaturesOnly(args.data, name)
        cal, ids = partition(name, len(train), args.phase)
        h, base = base_record(cell, seed)
        r.update(spec=PLAN, phase="100", checks=checks, validation=False, steps=4, count=len(ids),
                 batch_size=512, indices_sha256=digest(ids), calibration_sha256=list(map(digest, cal)),
                 input_sha256=pre["inputs"][cell]["input_sha256"], node_sha256=h, rows=[])
        metadata(r, commit, "100", cell, seed)
        for c, item in enumerate(base["rows"]):
            theta, bias = source_table(args, cell, seed, item)
            b = batch_of(train, cal[c], "cuda", torch.float)
            if graph_hash(b) != item["cal_graph_sha256"] or b.num_graphs != 256:
                raise ValueError("256 张校准图不符")
            plans, timing = calibrate(model, b, theta)
            locked = freeze(table_path(args.out, cell, seed, c), plans, theta)
            check_cal(timing, locked, model.cfg.width)
            delta = float((plans["A"]["offset"]-bias).abs().max())
            r["rows"].append(dict(c=c, q=item["q"], source=item["locked"]["file_sha256"],
                                  cal_graph_sha256=item["cal_graph_sha256"], locked=locked,
                                  offset_delta=delta, cal=timing))
            print("锁表", cell, seed, c, round(sum(v["seconds"] for v in timing["arms"].values()), 3),
                  flush=True)
        r["seconds"] = perf_counter()-begin
        finish(path, r)


def selections(root, commit, checks):
    pre = check_preflight(root, "100", commit)
    paths = [output(root, "selection", cell, seed) for cell, seed in CASES]
    if set((root/"selection").rglob("*.json")) != set(paths):
        raise ValueError("缺少首批锁表记录")
    records = []
    for (cell, seed), p in zip(CASES, paths, strict=True):
        row = read(p)
        base, _ = metadata(row, commit, "100", cell, seed)
        old = previous(cell, seed)
        if (row["checks"] != checks or row["seconds"] <= 0 or row["device"] != "cuda"
                or row["input_sha256"] != pre["inputs"][cell]["input_sha256"]
                or [r["c"] for r in row["rows"]] != [0, 1, 2]):
            raise ValueError("选档阶段凭证、设备或调试图不符")
        for item, source, ref in zip(row["rows"], base["rows"], old["rows"], strict=True):
            if (item["source"] != source["locked"]["file_sha256"] or item["offset_delta"] < 0
                    or item["q"] != source["q"] or item["cal_graph_sha256"] != source["cal_graph_sha256"]
                    or item["locked"]["base_sha256"] != ref["locked"]["theta_sha256"]
                    or item["cal"]["nodes"] != ref["cal"]["nodes"]):
                raise ValueError("选档输入被替换")
            check_cal(item["cal"], item["locked"], row["config"]["width"])
        records.append(row)
    manifest = dict(spec=PLAN, commit=commit, checks=checks, preflight=sha256(root/"preflight-100.json"),
                    files=[sha256(p) for p in paths],
                    tables=[[x["locked"]["file_sha256"] for x in r["rows"]] for r in records])
    return records, manifest


def sealed(root, commit, checks):
    records, digest = selections(root, commit, checks)
    if read(root/"sealed.json") != digest:
        raise ValueError("24 组锁表摘要不符")
    return records


def verify_private(args, commit, checks):
    """首次分类前对每份文件重验全部参数。确认前只能核对已有封存。"""
    path = args.out/"sealed.json"
    if args.phase == "100":
        start(path)
    elif args.phase != "101" or not path.is_file():
        raise ValueError("无已封存参数")
    records, manifest = selections(args.out, commit, checks)
    for (cell, seed), record in zip(CASES, records, strict=True):
        _, base = base_record(cell, seed)
        for entry, item in zip(record["rows"], base["rows"], strict=True):
            theta, _ = source_table(args, cell, seed, item)
            restore(table_path(args.out, cell, seed, item["c"]), entry["locked"], theta)
    if args.phase == "100":
        finish(path, manifest)
    return sealed(args.out, commit, checks)
