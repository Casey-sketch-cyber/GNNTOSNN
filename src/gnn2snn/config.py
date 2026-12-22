"""配置文件只列出组合间变化的字段。其余配方按任务 02 §4 固定。"""

import json
from dataclasses import dataclass
from pathlib import Path

INPUT_DIMS = {"mnist-sp": 3, "cifar10-sp": 5, "mnist-75": 3, "pascalvoc-sp": 14}
MODELS = ("gcn", "gin", "monet", "mlp", "gcn_plus", "gin_plus")
COMBINATIONS = {
    "mnist-sp": MODELS,
    "cifar10-sp": MODELS,
    "mnist-75": ("gcn", "gin", "gin_plus"),
    "pascalvoc-sp": ("gcn_plus",),
}


@dataclass(frozen=True)
class Config:
    dataset: str
    model: str
    layers: int
    width: int
    dropout: float
    lr: float
    readout_layers: int

    def __post_init__(self):
        if self.model not in COMBINATIONS.get(self.dataset, ()):
            raise ValueError(f"未列入阶段 0 的组合 {self.dataset}/{self.model}")
        if min(self.layers, self.readout_layers) < 1 or self.width < 4:
            raise ValueError("层数或宽度无效")
        if not 0 <= self.dropout < 1 or not self.lr > 0:
            raise ValueError("dropout 或学习率无效")
        if not self.plus and (
            self.dropout or self.readout_layers != (1 if self.model == "gin" else 3)
        ):
            raise ValueError("标准档使用固定读出结构，dropout 为 0")

    @classmethod
    def load(cls, path: Path) -> "Config":
        return cls(**json.loads(path.read_text(encoding="utf-8")))

    @property
    def plus(self) -> bool:
        return self.model.endswith("_plus")

    @property
    def node_task(self) -> bool:
        return self.dataset == "pascalvoc-sp"

    @property
    def classes(self) -> int:
        return 21 if self.node_task else 10

    @property
    def seeds(self) -> tuple[int, ...]:
        return (0, 1, 2, 3) if self.plus else (41, 95, 12, 35)

    @property
    def batch_size(self) -> int:
        return 50 if self.node_task else 16 if self.plus else 128

    @property
    def epochs(self) -> int:
        return 200 if self.plus else 1000

    @property
    def warmup(self) -> int:
        return 10 if self.node_task else 5 if self.plus else 0

    @property
    def weight_decay(self) -> float:
        return 1e-5 if self.plus and not self.node_task else 0.0

    @property
    def clip_norm(self) -> float | None:
        return 1.0 if self.plus and not self.node_task else None
