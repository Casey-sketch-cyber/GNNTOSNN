"""仅供 U6/U7 使用的线性拆分与收敛核验，不拟合转换参数。"""

from contextlib import ExitStack

import torch
from torch import Tensor, nn
from torch_geometric.data import Batch

from gnn2snn.metrics import output_error
from gnn2snn.neurons import IntegrateAndFire
from gnn2snn.teachers import Teacher


def _relus(model: Teacher) -> list[nn.ReLU]:
    if any(layer.training for layer in model.modules()):
        raise ValueError("核对拆分前须调用 eval()")
    return [layer for layer in model.modules() if isinstance(layer, nn.ReLU)]


def _trace(model, batch, relus, replay=None):
    """以模块为键，避免依赖模块的注册次序。replay 为空字典时切断所有 ReLU。"""
    pre, post, residual = {}, {}, {}

    def activation(layer, args, result):
        if layer in pre:
            raise ValueError("每个 ReLU 只能出现一次")
        pre[layer] = args[0]
        post[layer] = result
        if replay is not None:
            return replay[layer] if layer in replay else torch.zeros_like(result)

    def block(layer, args, result):
        residual[layer] = result

    with ExitStack() as stack:
        for layer in relus:
            stack.enter_context(layer.register_forward_hook(activation))
        for layer in model.blocks:
            stack.enter_context(layer.register_forward_hook(block))
        logits = model(batch)
    if len(pre) != len(relus):
        raise ValueError("存在未执行的 ReLU")
    return pre, post, residual, logits


@torch.no_grad()
def check_split(model: Teacher, batch: Batch) -> dict:
    """逐个放回 ReLU 输出，检查所有前激活、最终得分和标准档的残差流。"""
    relus = _relus(model)
    target, post, streams, logits = _trace(model, batch, relus)
    static, _, baseline, offset = _trace(model, batch, relus, {})
    rebuilt = {layer: value.clone() for layer, value in static.items()}
    scores = offset.clone()
    for source in relus:
        values, _, _, contribution = _trace(model, batch, relus, {source: post[source]})
        for layer in relus:
            rebuilt[layer] += values[layer] - static[layer]
        scores += contribution - offset
    errors = [(target[k] - rebuilt[k]).abs().max().item() for k in relus]
    return {
        "relu_errors": errors,
        "logit_error": (scores - logits).abs().max().item(),
        "dynamic_min": [(streams[k] - baseline[k]).min().item() for k in streams],
    }


@torch.no_grad()
def convergence(model: Teacher, batch: Batch, steps=(64, 256, 1024)) -> dict[int, float]:
    """仅在同一组小图上检验极限，不能用于报告真实数据的转换精度。"""
    if not steps or min(steps) < 1:
        raise ValueError("时间步必须为正整数")
    relus = _relus(model)
    _, post, _, reference = _trace(model, batch, relus)
    neurons = {}
    for layer, activation in post.items():
        maximum = activation.amax(dim=0)
        threshold = torch.where(maximum > 0, maximum, 1e-3)
        neurons[layer] = IntegrateAndFire(threshold)

    def fire(layer: nn.Module, args: tuple[Tensor], result: Tensor) -> Tensor:
        neuron = neurons[layer]
        return neuron.step(args[0]) * neuron.threshold

    total = torch.zeros_like(reference)
    errors = {}
    with ExitStack() as stack:
        for layer in relus:
            stack.enter_context(layer.register_forward_hook(fire))
        for tick in range(1, max(steps) + 1):
            total += model(batch)
            if tick in steps:
                errors[tick] = output_error(reference, total / tick)
    return errors
