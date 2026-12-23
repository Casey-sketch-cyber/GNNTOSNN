"""Benchmarking GNNs 与 GNN+ 教师。所有 ReLU 都是独立模块，供 U6/U7 定位。"""

from torch import Tensor, nn
from torch_geometric.data import Batch
from torch_geometric.nn import global_add_pool, global_mean_pool

from gnn2snn.config import INPUT_DIMS, Config

from .layers import GCNBlock, GINBlock, MoNetBlock, PlusBlock


def readout(cfg: Config) -> nn.Sequential:
    d = cfg.width
    dimensions = [d] * cfg.readout_layers if cfg.plus else [d, d // 2, d // 4]
    layers = []
    for left, right in zip(dimensions[:-1], dimensions[1:], strict=True):
        layers.extend([nn.Linear(left, right), nn.ReLU()])
    return nn.Sequential(*layers, nn.Linear(dimensions[-1], cfg.classes))


class Teacher(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        inputs, d = INPUT_DIMS[cfg.dataset], cfg.width
        self.blocks = nn.ModuleList()
        if cfg.model == "mlp":
            layers = []
            for i in range(cfg.layers):
                layers.extend([nn.Linear(d if i else inputs, d), nn.ReLU()])
            self.embed = nn.Sequential(*layers)
        else:
            self.embed = nn.Linear(inputs, d)
            standard = {"gcn": GCNBlock, "gin": GINBlock, "monet": MoNetBlock}
            for _ in range(cfg.layers):
                block = PlusBlock(cfg.model, d, cfg.dropout) if cfg.plus else standard[cfg.model](d)
                self.blocks.append(block)
        if cfg.model == "gin":
            self.heads = nn.ModuleList(nn.Linear(d, cfg.classes) for _ in range(cfg.layers + 1))
        else:
            self.head = readout(cfg)

    def forward(self, batch: Batch) -> Tensor:
        x = self.embed(batch.x)
        groups, size = batch.batch, batch.num_graphs
        if self.cfg.model == "gin":
            score = self.heads[0](global_add_pool(x, groups, size))
            for i, block in enumerate(self.blocks, 1):
                x = block(x, batch.edge_index)
                score = score + self.heads[i](global_add_pool(x, groups, size))
            return score

        for block in self.blocks:
            x = block(x, batch.edge_index)
        if not self.cfg.node_task:
            x = global_mean_pool(x, groups, size)
        return self.head(x)


def original_teacher(cfg: Config) -> Teacher:
    """仅供读取原版档案和复核历史诊断，正式训练始终使用 Teacher。"""
    model = Teacher(cfg)
    if cfg.model == "gin_plus":
        for block in model.blocks:
            block.conv = block.conv.conv
    return model
