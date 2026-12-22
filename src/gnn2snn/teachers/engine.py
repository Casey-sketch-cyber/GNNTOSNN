"""任务 02 §4 的每轮训练、验证和停止规则。"""

import math
from time import perf_counter

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from gnn2snn.config import Config


def optimization(model: nn.Module, cfg: Config):
    if cfg.plus:
        opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)

        def scale(step: int) -> float:
            if step < cfg.warmup:
                return max(1e-6, step / cfg.warmup)
            progress = (step - cfg.warmup) / (cfg.epochs - cfg.warmup)
            return (1 + math.cos(math.pi * progress)) / 2

        return opt, torch.optim.lr_scheduler.LambdaLR(opt, scale)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    return opt, torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)


def should_stop(cfg: Config, epoch: int, lr: float, seconds: float) -> bool:
    return epoch >= cfg.epochs or (not cfg.plus and (lr < 1e-5 or seconds >= 12 * 3600))


def cross_entropy(logits: Tensor, y: Tensor, node_task: bool) -> Tensor:
    if not node_task:
        return F.cross_entropy(logits, y)
    # 按整批节点计算类别权重。未出现的类别不参与分母。
    counts = logits.new_zeros(logits.size(1))
    counts.scatter_add_(0, y, torch.ones_like(y, dtype=logits.dtype))
    weights = 1 - counts / y.numel()
    return F.cross_entropy(logits, y, weight=weights)


def score(confusion: Tensor, node_task: bool) -> float:
    """行是真值，列是预测；宏 F1 取全部节点上真值和预测类别的并集。"""
    matrix = confusion.double()
    if not node_task:
        return (100 * matrix.trace() / matrix.sum()).item()
    denominator = matrix.sum(0) + matrix.sum(1)
    valid = denominator > 0
    return (2 * matrix.diag()[valid] / denominator[valid]).mean().item()


def epoch_pass(model, loader, cfg, device, optimizer=None) -> dict:
    training = optimizer is not None
    model.train(training)
    start = perf_counter()
    confusion = torch.zeros(cfg.classes**2, dtype=torch.long, device=device)
    losses = torch.zeros((), dtype=torch.float64, device=device)
    with torch.set_grad_enabled(training):
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            y = batch.y.reshape(-1)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(batch)
            loss = cross_entropy(logits, y, cfg.node_task)
            if training:
                loss.backward()
                if cfg.clip_norm is not None:
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.clip_norm)
                optimizer.step()
            losses += loss.detach()
            indices = cfg.classes * y + logits.detach().argmax(dim=-1)
            confusion.scatter_add_(0, indices, torch.ones_like(indices))
    # Benchmarking 的调度器使用批次损失的算术平均值。item() 在计时结束前同步 CUDA。
    mean_loss = losses.item() / len(loader)
    if not math.isfinite(mean_loss):
        raise FloatingPointError("训练或评估出现非有限损失")
    metric = score(confusion.view(cfg.classes, cfg.classes), cfg.node_task)
    return {"loss": mean_loss, "score": metric, "seconds": perf_counter() - start}
