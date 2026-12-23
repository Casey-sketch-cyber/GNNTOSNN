"""03f 登记前估算 CPU 复核开销。只构造随机输入的环图，不装入实验图或权重。"""
import json
from pathlib import Path
from time import perf_counter

import torch
from torch_geometric.data import Batch, Data

from attribution_reference import gin_explicit
from receiver_reference import explicit
from gnn2snn.config import Config
from gnn2snn.convert.receiver_timing import SITES, simulate
from gnn2snn.teachers import Teacher


def synthetic(count, dim, size):
    items = []
    for i in range(256):
        n = count // 256 + int(i < count % 256)
        a = torch.arange(n).repeat_interleave(8)
        b = (a + torch.arange(1, 9).repeat(n)) % n
        items.append(Data(x=torch.randn(n, dim, dtype=torch.double),
                          edge_index=torch.stack((a, b))))
    return Batch.from_data_list(items[:size])


@torch.no_grad()
def run(ds, nodes, dim, size):
    torch.manual_seed(0)
    cfg = Config.load(Path("configs") / ds / "gin.json")
    model = Teacher(cfg).double().eval()
    graph = synthetic(nodes, dim, size)
    assert graph.num_graphs == size and "y" not in graph
    if size == 256:
        assert graph.num_nodes == nodes
    w = model.state_dict()
    theta = {k: torch.ones(cfg.width, dtype=torch.double) for k in SITES}
    codes = {k: torch.full((cfg.width,), 0 if k == SITES[0] else 2, dtype=torch.int8)
             for k in SITES}
    ref, target = gin_explicit(w, graph)

    def one(method):
        start = perf_counter()
        if method == "step":
            z, rec = simulate(model, graph, theta, "M", codes, capture=True)
            events = {k: torch.stack(r["events"]).sum(0, dtype=torch.int16)
                      for k, r in rec.items()}
        else:
            z, _, events = explicit(w, graph, theta, "M", codes)
        out = z + (ref - z).mean(0)
        err = sum(((events[k] * theta[k] / 4 - x).square().sum() / x.square().sum())
                  for k, x in target.items()) / len(target)
        assert torch.isfinite(err) and torch.isfinite(out).all()
        return perf_counter() - start

    return dict(dataset=ds, nodes=graph.num_nodes, edges=graph.edge_index.size(1), size=size,
                seconds={path: [one(path) for _ in range(4)] for path in ("step", "layer")})


def main():
    if torch.cuda.is_available():
        raise RuntimeError("合成计时请隐藏 GPU")
    torch.set_num_threads(4)
    rows = []
    for ds, n, d in (("mnist-sp", 18095, 3), ("cifar10-sp", 30246, 5)):
        for size in (256, 32):
            rows.append(run(ds, n, d, size))
    costs = {size: sum(max(s[1:]) for item in rows if item["size"] == size
                       for s in item["seconds"].values()) for size in (256, 32)}
    full = 600 + 1.25 * costs[256] * 1691
    smaller = 600 + 1.25 * (costs[256] * 910 + costs[32] * 781)
    print(json.dumps(dict(seed=0, threads=torch.get_num_threads(), torch=str(torch.__version__),
                          rows=rows, full=full, reduced=smaller), allow_nan=False))


if __name__ == "__main__":
    main()
