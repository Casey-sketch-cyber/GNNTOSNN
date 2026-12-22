"""阶段 0 使用的非泄漏、减阈值复位 IF。"""

import torch
from torch import Tensor


class IntegrateAndFire:
    """每步至多一次发放。状态只属于当前批次的一次仿真。"""

    def __init__(self, threshold: Tensor):
        if not torch.isfinite(threshold).all() or (threshold <= 0).any():
            raise ValueError("阈值必须为有限正数")
        self.threshold = threshold
        self.voltage = threshold * 0.5

    def step(self, current: Tensor) -> Tensor:
        self.voltage = self.voltage + current
        spikes = self.voltage >= self.threshold
        self.voltage = self.voltage - spikes * self.threshold
        return spikes
