"""任务 02 §8 的 T=4 计时原型，不用于精度对比。"""

from copy import deepcopy

import torch
from spikingjelly.activation_based import functional, neuron, surrogate
from torch import nn

from gnn2snn.teachers import Teacher


class TimingPrototype(nn.Module):
    def __init__(self, teacher: Teacher):
        super().__init__()
        self.model = deepcopy(teacher)
        for name, module in list(self.model.named_modules()):
            if isinstance(module, nn.ReLU):
                self.model.set_submodule(
                    name, neuron.IFNode(v_reset=None, surrogate_function=surrogate.ATan())
                )

    def forward(self, batch):
        functional.reset_net(self.model)
        return torch.stack([self.model(batch) for _ in range(4)]).mean(0)
