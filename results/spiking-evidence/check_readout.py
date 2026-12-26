"""只核对标准 GIN 读出的代数恒等式。CPU 双精度，合成图，无训练或真实样本。"""
from pathlib import Path

import torch
from torch_geometric.data import Batch, Data

from gnn2snn.config import Config
from gnn2snn.direct_train.network import Direct


def synthetic_graphs():
    # 每条无向边写为两个方向，另含一张无边图，避免只检验同一种求和。
    links = [
        [[0, 0, 0], [1, 2, 3]],
        [[0, 1, 2], [1, 2, 3]],
        [[], []],
    ]
    graphs = []
    for size, ends in zip((4, 4, 3), links, strict=True):
        edges = torch.tensor(ends, dtype=torch.long)
        graphs.append(Data(x=torch.randn(size, 5, dtype=torch.float64),
                           edge_index=torch.cat((edges, edges.flip(0)), dim=1)))
    return Batch.from_data_list(graphs)


@torch.no_grad()
def verify(kind, threshold):
    torch.manual_seed(21037)
    batch = synthetic_graphs()
    root = Path(__file__).resolve().parents[2]
    cfg = Config.load(root / "configs/cifar10-sp/gin.json")
    steps = 8
    model = Direct(cfg, steps=steps, threshold=threshold, kind=kind).double().eval()
    # 未训练网络在评估模式可能完全不发放。用固定偏置覆盖多种发放次数。
    for block in model.blocks:
        block.mlp[4].bias.copy_(torch.linspace(-0.2, 2.6, cfg.width, dtype=torch.float64))
    branches = []

    def capture(_module, _inputs, out):
        branches.append(out.detach().clone())

    hooks = [block.mlp.register_forward_hook(capture) for block in model.blocks]
    try:
        actual = model(batch)
    finally:
        for handle in hooks:
            handle.remove()
    assert len(branches) == cfg.layers and len(model.heads) == cfg.layers + 1
    assert all(s.shape == (steps, batch.num_nodes, cfg.width) and
               torch.all((s == 0) | (s == 1)) for s in branches)
    assert all(not torch.equal(s, s.flip(0)) for s in branches)

    # 按图直接取实数嵌入总和和每块各通道的发放次数。
    # 不重新计算后面的神经元，不把读出恒等式当作完整网络的时序置乱实验。
    x = model.embed(batch.x)
    weights = torch.stack([head.weight for head in model.heads])
    bias = torch.stack([head.bias for head in model.heads]).sum(0)

    def reconstruct(outputs):
        values = []
        for graph in range(batch.num_graphs):
            mask = batch.batch == graph
            score = bias + weights.sum(0) @ x[mask].sum(0)
            for k, s in enumerate(outputs, 1):
                count = s[:, mask].sum((0, 1))
                score = score + weights[k:].sum(0) @ (count / steps)
            values.append(score)
        return torch.stack(values)

    predicted = reconstruct(branches)
    torch.testing.assert_close(predicted, actual, rtol=1e-12, atol=1e-12)
    changed = [s.flip(0) for s in branches]
    assert torch.equal(predicted, reconstruct(changed))
    return (actual - predicted).abs().max().item(), sum(int(s.sum()) for s in branches)


if __name__ == "__main__":
    torch.set_num_threads(1)
    for cell, theta in (("IF", 4.0), ("LIF", 1.0)):
        error, events = verify(cell, theta)
        print(f"{cell}    max_error={error:.3e}    events={events}")
