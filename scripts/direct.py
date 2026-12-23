"""每个组合一个独立工作进程。重复调用可从已完成的候选或轮末恢复。"""
import argparse
import json
from pathlib import Path

import torch
from timing import direct_case, measure
from gnn2snn.graphs import load_split
from gnn2snn.stage0 import configurations, require_clean
from gnn2snn.teachers.train import identity, fit
from gnn2snn.teachers.state import revision


def choose(score):
    def search(evaluate):
        values = [1., .5, 2.]
        best = max(values, key=evaluate)
        for _ in range(2):
            if best not in (min(values), max(values)):
                break
            extra = best * (.5 if best == min(values) else 2)
            values.append(extra)
            best = max((best, extra), key=evaluate)
        return best

    factor = search(lambda f: score(f, 1., "IF"))
    threshold = search(lambda t: score(factor, t, "IF"))
    kind = max(("IF", "LIF"), key=lambda k: score(factor, threshold, k))
    return dict(factor=factor, threshold=threshold, kind=kind, steps=4)


def save(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def run(args):
    require_clean()
    device = torch.device("cuda")
    cases = [(p, c) for p, c in configurations() if direct_case(c)]
    path, cfg = cases[args.index]
    root = args.output / cfg.dataset / cfg.model
    root.mkdir(parents=True, exist_ok=True)
    seed = cfg.seeds[0]
    if args.speed:
        file = root / "speed.json"
        if file.exists():
            raise FileExistsError(file)
        train = load_split(args.data, cfg.dataset, "train")
        row = identity(path, cfg, seed, device, True)
        row.update(mode="timing", prototype=measure(cfg, train, True, device),
                   joint=measure(cfg, train, "joint", device))
        row["speedup"] = row["prototype"]["mean_seconds"] / row["joint"]["mean_seconds"]
        save(file, row)
        return

    records = {}
    def score(factor, threshold, kind):
        key = f"{factor}-{threshold}-{kind}"
        if key not in records:
            work = root / key
            target = work / "reports" / cfg.dataset / cfg.model / f"seed{seed}/T4.json"
            if not target.exists():
                ckpt = work / "full" / cfg.dataset / cfg.model / f"seed{seed}/T4/checkpoint.pt"
                fit(path, args.data, work, seed, device, full=True, resume=ckpt.exists(),
                    results=work / "reports", tuning=True,
                    direct=dict(factor=factor, threshold=threshold, kind=kind, steps=4))
            row = json.loads(target.read_text())
            if row["commit"] != revision():
                raise ValueError("候选提交不一致")
            records[key] = row
            save(root / "trials.json", records)
            if args.index == 0 and len(records) == 1 and row["val_score"] < 86.76:
                if not (root / "checked").exists():
                    raise RuntimeError("先核验重置、BN 和梯度")
        return records[key]["val_score"]

    selected = choose(score)
    save(root / "selected.json", selected)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=int, choices=range(8))
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--speed", action="store_true")
    run(parser.parse_args())
