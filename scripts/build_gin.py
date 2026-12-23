"""生成缓存或训练一个新拓扑的 GIN。"""
import argparse
import json
from pathlib import Path
import torch
from gnn2snn.stage0 import require_clean
from gnn2snn.stage1 import graphs, edges, indices, digest
from gnn2snn.teachers.state import revision, versions, sha256
from gnn2snn.teachers.train import fit


def prepare(data, dataset, root, s):
    root.mkdir(parents=True, exist_ok=True)
    stats = dict(s=s, dataset=dataset, commit=revision(), versions=versions(),
                 gpu=None, seed="图序号 + 100000 × 是否验证集", weights_sha256=None)
    for split in ("train", "val"):
        ds = graphs(data, dataset, split)
        if split == "train":
            stats["calibration_sha256"] = [digest(i) for i in indices(len(ds))[0]]
        parts, counts = [], []
        for i, graph in enumerate(ds):
            e = edges(graph.x[:, -2:], split, i, s)
            parts.append(e)
            counts.append(torch.bincount(e[1], minlength=len(graph.x)))
        ptr = torch.tensor([0] + [e.size(1) for e in parts]).cumsum(0)
        dest = root / f"{split}.pt"
        torch.save((torch.cat(parts, 1), ptr), dest)
        d = torch.cat(counts).double()
        stats[split] = dict(sha256=sha256(dest), graphs=len(ds), nodes=len(d),
                            mean=d.mean().item(), std=d.std(correction=0).item(),
                            histogram=torch.bincount(d.long()).tolist())
    (root / "stats.json").write_text(json.dumps(stats, indent=2))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("dataset", choices=["mnist-sp", "cifar10-sp"])
    p.add_argument("s", type=int, choices=[0, 2, 4])
    p.add_argument("seed", type=int, nargs="?")
    a = p.parse_args()
    require_clean()
    root = a.output / "builds" / a.dataset / f"s{a.s}"
    if a.seed is None:
        if not (root / "stats.json").exists():
            prepare(a.data, a.dataset, root, a.s)
        return
    stats = json.loads((root / "stats.json").read_text())
    key = Path(a.dataset) / "gin" / f"seed{a.seed}"
    if (root / "reports" / key).with_suffix(".json").exists():
        return
    fit(Path("configs") / a.dataset / "gin.json", a.data, root, a.seed,
        torch.device("cuda"), full=True, build=stats, results=root / "reports",
        resume=(root / "build" / key / "checkpoint.pt").exists())


if __name__ == "__main__":
    main()
