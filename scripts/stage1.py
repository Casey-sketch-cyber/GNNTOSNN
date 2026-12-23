"""一个进程核验一份教师的三个校准种子。"""
import argparse
import json
from pathlib import Path
import torch
from gnn2snn.stage0 import configurations, require_clean, ROOT
from gnn2snn.stage1 import graphs, Built, batch_of, indices, digest
from gnn2snn.teachers import Teacher
from gnn2snn.teachers.state import revision, sha256, versions
from gnn2snn.convert import check_split, convergence
from gnn2snn.convert.measure import calibrate, evaluate


def cases():
    for path, cfg in configurations():
        if not cfg.node_task:
            for s in ([None, 0, 2, 4] if cfg.model == "gin" and cfg.dataset != "mnist-75" else [None]):
                for seed in cfg.seeds:
                    yield cfg, seed, s


def destination(out, debug, cfg, seed, s):
    return (out / ("debug" if debug else "validation") / cfg.dataset /
            (cfg.model if s is None else f"s{s}") / f"seed{seed}.json")


@torch.no_grad()
def run(data, out, teachers, debug, index):
    require_clean()
    cfg, seed, s = list(cases())[index]
    dest = destination(out, debug, cfg, seed, s)
    if dest.exists():
        return
    root = ROOT / "d15" if cfg.model == "gin_plus" else ROOT
    records = root / "teachers"
    if s is not None:
        teachers = out / "builds" / cfg.dataset / f"s{s}"
        records = teachers / "reports"
    record = json.loads((records / cfg.dataset / cfg.model / f"seed{seed}.json").read_text())
    weights = teachers / record["weights_file"]
    if sha256(weights) != record["weights_sha256"]:
        raise ValueError("教师权重不符")
    def load(split):
        ds = graphs(data, cfg.dataset, split)
        if s is not None:
            ds = Built(ds, teachers / f"{split}.pt", record["build"][split]["sha256"])
        return ds
    train = load("train")
    cal, dev = indices(len(train))
    ds = train if debug else load("val")
    ids = dev if debug else torch.arange(len(ds))
    assert len(ids) == (1000 if debug else 5000)
    model = Teacher(cfg).eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    model.cuda()
    e1 = s is None and cfg.dataset != "mnist-75"
    g1 = e1 and cfg.model == "gin"
    result = dict(commit=revision(), versions=versions(), gpu=torch.cuda.get_device_name(),
                  dataset=cfg.dataset, model=cfg.model, s=s, seed=seed,
                  weights_sha256=record["weights_sha256"], teacher_commit=record["commit"],
                  calibration_sha256=[digest(x) for x in cal], debug=debug, rows=[])
    steps = [1, 2, 4, 8, 16, 32] + ([20] if cfg.dataset == "mnist-75" else [])
    for dtype in ([torch.float, torch.double] if g1 else [torch.float]):
        model.to(dtype)
        double = dtype == torch.double
        batches = [(i, batch_of(ds, i, "cuda", dtype, True)) for i in ids.split(512)]
        for c, subset in enumerate(cal):
            b = batch_of(train, subset, "cuda", dtype)
            plan = calibrate(model, b, c, subset, [4] if double else steps,
                             e1 and not double, s is None and not double)
            row = evaluate(model, batches, "train" if debug else "val", c, plan)
            result["rows"].append(dict(c=c, double=double, **row))
            print(index, c, dtype, "完成", flush=True)
    if e1:
        model.double()
        b = batch_of(ds, ids[:64], "cuda", torch.double)
        result.update(split=check_split(model, b), convergence=convergence(model, b))
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, allow_nan=False))
    tmp.replace(dest)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("data", "out", "teachers"):
        p.add_argument(arg, type=Path)
    p.add_argument("index", type=int)
    p.add_argument("--debug", action="store_true")
    run(**vars(p.parse_args()))
