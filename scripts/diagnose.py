"""强档教师的单因素诊断。只训练、验证，独立输出，不访问测试集。"""

import argparse
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.loader import DataLoader

from gnn2snn.config import Config
from gnn2snn.graphs import load_split
from gnn2snn.stage0 import require_clean
from gnn2snn.teachers import Teacher
from gnn2snn.teachers.engine import epoch_pass, optimization
from gnn2snn.teachers.state import atomic_save, restore_rng, rng_state, seed_all, sha256
from gnn2snn.teachers.train import identity


VARIANTS = ("readout_l2", "positive_neighbors", "loss_homogeneous")


class ReadoutReLU(nn.ReLU):
    """复现 GraphGym 隐藏层的 ReLU 后 L2 归一化。"""

    def forward(self, x):
        return F.normalize(super().forward(x), p=2, dim=1)


class PositiveNeighbors(nn.Module):
    """不改变自己这一项，邻居消息等价于所有边特征为零的 GINEConv。"""

    def __init__(self, conv):
        super().__init__()
        self.conv = conv
        self.gate = nn.ReLU()

    def forward(self, x, edge_index):
        return self.conv((self.gate(x), x), edge_index)


def scale_loss_logits(layer, args, logits):
    """只在训练时对 [h, 1] 归一化。评估时保留原始线性得分和偏置。"""
    if layer.training:
        (hidden,) = args
        return logits * torch.rsqrt(1 + hidden.square().sum(dim=-1, keepdim=True))
    return logits


def change_one(model, variant):
    cfg = model.cfg
    if not cfg.plus or cfg.node_task:
        raise ValueError("只诊断图分类强档")
    if variant == "readout_l2" and cfg.readout_layers > 1:
        for i, layer in enumerate(model.head):
            if isinstance(layer, nn.ReLU):
                model.head[i] = ReadoutReLU()
    elif variant == "loss_homogeneous" and cfg.readout_layers == 2:
        model.head[-1].register_forward_hook(scale_loss_logits)
    elif variant == "positive_neighbors" and cfg.model == "gin_plus":
        for block in model.blocks:
            block.conv = PositiveNeighbors(block.conv)
    else:
        raise ValueError("该对照不适用于所选教师")


def run(path, data, output, seed, variant, device, resume=False):
    cfg = Config.load(path)
    if seed not in cfg.seeds:
        raise ValueError("种子与正式配方不符")
    meta = identity(path, cfg, seed, device, True)
    meta.update(mode="validation_only", variant=variant)
    folder = output / "diagnostics" / variant / cfg.dataset / cfg.model / f"seed{seed}"
    ckpt, weights, result = (folder / f for f in ("checkpoint.pt", "teacher.pt", "result.json"))
    if result.exists():
        raise FileExistsError(result)
    if resume and not ckpt.exists():
        raise FileNotFoundError(ckpt)
    seed_all(seed)
    generator = torch.Generator().manual_seed(seed)
    kwargs = {"batch_size": cfg.batch_size, "pin_memory": device.type == "cuda"}
    train = load_split(data, cfg.dataset, "train")
    val = load_split(data, cfg.dataset, "val")
    training = DataLoader(train, shuffle=True, generator=generator, **kwargs)
    validation = DataLoader(val, **kwargs)
    model = Teacher(cfg)
    change_one(model, variant)
    model.to(device)
    opt, scheduler = optimization(model, cfg)
    history = []
    best = None
    folder.mkdir(parents=True, exist_ok=resume)
    if resume:
        state = torch.load(ckpt, weights_only=True, map_location="cpu")
        if state["meta"] != meta:
            raise ValueError("诊断断点身份不符")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, best = state["history"], state["best"]
        restore_rng(state["rng"], generator, device)
    for epoch in range(len(history) + 1, cfg.epochs + 1):
        lr = opt.param_groups[0]["lr"]
        tr = epoch_pass(model, training, cfg, device, opt)
        va = epoch_pass(model, validation, cfg, device)
        scheduler.step()
        if best is None or va["score"] > max(r["val_score"] for r in history):
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        row = dict(
            epoch=epoch,
            lr=lr,
            train_loss=tr["loss"],
            val_loss=va["loss"],
            train_score=tr["score"],
            val_score=va["score"],
            train_seconds=tr["seconds"],
            val_seconds=va["seconds"],
        )
        history.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        atomic_save(
            dict(
                meta=meta,
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                scheduler=scheduler.state_dict(),
                best=best,
                history=history,
                rng=rng_state(generator, device),
            ),
            ckpt,
        )

    selected = max(history, key=lambda r: r["val_score"])
    atomic_save(best, weights)
    report = dict(
        **meta,
        selected_epoch=selected["epoch"],
        val_score=selected["val_score"],
        epochs=len(history),
        history=history,
        weights_sha256=sha256(weights),
        weights_file=weights.relative_to(output).as_posix(),
        parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
    )
    tmp = result.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(result)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    require_clean()
    run(
        args.config,
        args.data,
        args.output,
        args.seed,
        args.variant,
        torch.device("cuda"),
        args.resume,
    )


if __name__ == "__main__":
    main()
