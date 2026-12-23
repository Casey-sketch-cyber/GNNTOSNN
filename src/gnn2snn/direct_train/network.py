"""在第一个神经元处引入时间轴，共享图结构。"""
import torch
from torch import nn
from gnn2snn.config import Config
from spikingjelly.activation_based import layer, neuron, surrogate

from gnn2snn.teachers import Teacher


class TuneConfig(Config):
    @property
    def epochs(self):
        return 50 if self.plus else super().epochs

    @property
    def warmup(self):
        return round(5 * 50 / 200) if self.plus else 0


class JointBN(nn.BatchNorm1d):
    def forward(self, x):
        if x.ndim == 2:
            return super().forward(x)
        return super().forward(x.flatten(0, 1)).view_as(x)


class Steps(nn.Module):
    def __init__(self, steps, threshold, kind):
        super().__init__()
        self.steps = steps
        cls = {"IF": neuron.IFNode, "LIF": neuron.LIFNode}[kind]
        self.node = cls(v_threshold=float(threshold), v_reset=None,
                        surrogate_function=surrogate.ATan(), step_mode="m")

    def forward(self, x):
        if x.ndim == 2:
            x = x.expand(self.steps, -1, -1)
        return self.node(x)


class Direct(Teacher):
    def __init__(self, cfg, steps=4, threshold=1., kind="IF"):
        super().__init__(cfg)
        for name, mod in list(self.named_modules()):
            if isinstance(mod, nn.ReLU):
                self.set_submodule(name, Steps(steps, threshold, kind))
            elif isinstance(mod, nn.Dropout):
                self.set_submodule(name, layer.Dropout(mod.p, step_mode="m"))
            elif isinstance(mod, nn.BatchNorm1d):
                self.set_submodule(name, JointBN(mod.num_features))
        self.memories = [m for m in self.modules() if isinstance(m, (neuron.IFNode, neuron.LIFNode, layer.Dropout))]

    def forward(self, batch):
        for module in self.memories:
            module.reset()
        return super().forward(batch).mean(0)
