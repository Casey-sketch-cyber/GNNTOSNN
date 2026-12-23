"""单个教师的训练入口。默认只抽取训练集做两轮单批核验。"""

import json
import os
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import torch
from torch.utils.data import Subset
from torch_geometric.loader import DataLoader

from gnn2snn.config import Config
from gnn2snn.graphs import load_split
from gnn2snn.graphs.archives import ARCHIVES
from gnn2snn.graphs.datasets import SPLIT_SEED
from gnn2snn.stage0 import D15_VARIANT, ROOT

from .engine import epoch_pass, optimization, should_stop
from .model import Teacher
from .state import atomic_save, restore_rng, revision, rng_state, seed_all, sha256, versions


def datasets(root: Path, cfg: Config, full: bool):
    train = load_split(root, cfg.dataset, "train")
    if full:
        return train, load_split(root, cfg.dataset, "val")
    # 开发用两个互斥小批，均出自训练集；不加载验证或测试标签。
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    count = cfg.batch_size
    indices = torch.randperm(len(train), generator=generator)[: 2 * count].tolist()
    if len(indices) != 2 * count:
        raise ValueError("小批量核验至少需要两个批次")
    return Subset(train, indices[:count]), Subset(train, indices[count:])


def identity(config_path, cfg, seed, device, full):
    path = config_path.resolve()
    repo = Path.cwd().resolve()
    return {
        "mode": "full" if full else "smoke",
        "commit": revision(),
        "config_path": path.relative_to(repo).as_posix()
        if path.is_relative_to(repo)
        else path.name,
        "config_sha256": sha256(config_path),
        "config": asdict(cfg),
        "batch_size": cfg.batch_size,
        "archive_sha256": ARCHIVES[cfg.dataset][1],
        "split_seed": SPLIT_SEED,
        "seed": seed,
        "versions": versions(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "metric": "macro_f1" if cfg.node_task else "accuracy_percent",
        "selection": "best_validation" if cfg.plus else "last",
    }


def _durable(path: Path) -> None:
    if path.is_file():
        with path.open("r+b") as f:
            os.fsync(f.fileno())
    if os.name == "posix":
        parent = path if path.is_dir() else path.parent
        fd = os.open(parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def fit(
    config_path: Path,
    data: Path,
    output: Path,
    seed: int,
    device: torch.device,
    *,
    full: bool = False,
    resume: bool = False,
    stop_after: int | None = None,
    results: Path | None = None,
    build=None,
    direct=None,
    tuning=False,
    before_test=None,
) -> dict | None:
    """stop_after 只在轮末中断并留断点，绝不把提前中断当成训练结束。"""
    cfg = Config.load(config_path)
    if seed not in cfg.seeds:
        raise ValueError(f"该配方的种子应为 {cfg.seeds}")
    if stop_after is not None and stop_after < 1:
        raise ValueError("中断轮数必须为正")
    if build is not None and direct is not None:
        raise ValueError("建图实验与直接训练不能同时启用")
    if direct is not None and not direct:
        raise ValueError("直接训练配置不能为空")
    evaluate_test = full and build is None and not tuning
    if before_test is not None and not (direct and evaluate_test):
        raise ValueError("正式评测检查仅适用于完整直接训练")
    meta = identity(config_path, cfg, seed, device, full)
    if build is not None:
        if cfg.model != "gin" or not full or results is None:
            raise ValueError("建图实验仅训练 GIN，结果单独保存")
        meta.update(build=build, mode="build")
    if tuning and (not direct or not full):
        raise ValueError("调参需要直接训练配置")
    if direct:
        from gnn2snn.direct_train.network import Direct, TuneConfig
        if results is None:
            raise ValueError("直接训练必须单列结果目录")
        if tuning:
            cfg = TuneConfig(**asdict(cfg))
        from dataclasses import replace
        cfg = replace(cfg, lr=cfg.lr * direct["factor"])
        meta.update(direct=direct, tuning=tuning, selection="best_validation",
                    config=asdict(cfg), epochs_limit=cfg.epochs, warmup=cfg.warmup)
    key = Path(cfg.dataset) / cfg.model / f"seed{seed}"
    d15 = not direct and full and cfg.model == "gin_plus"
    if d15:
        meta.update(variant=D15_VARIANT, training_commit=meta["commit"],
                    evaluation_commit=meta["commit"])
    if results is None:
        results = (ROOT / "d15" if d15 else ROOT) / "teachers"
    if direct:
        key = key / ("T%d" % direct["steps"])
    folder = output / ("d15" if d15 else meta["mode"]) / key
    checkpoint = folder / "checkpoint.pt"
    result = (results / key).with_suffix(".json") if full else folder / "smoke.json"
    marker = result.with_suffix(".test-started.tmp")
    # D15 与直接训练的评测凭据随权重保存，切换代码副本也不能重评。
    claim = folder / "test-claim.json"
    if (result.exists() or marker.exists() or ((d15 or direct) and claim.exists())
            or (before_test is not None and result.with_suffix(".json.tmp").exists())):
        raise FileExistsError(f"本设置已经评估或开始评估，拒绝重复执行 {key}")
    if resume and not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    folder.mkdir(parents=True, exist_ok=resume)
    seed_all(seed)
    cuda = device.type == "cuda"
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    generator = torch.Generator().manual_seed(seed)
    if build is None:
        train, val = datasets(data, cfg, full)
    else:
        from gnn2snn.stage1 import Built, graphs
        train, val = (Built(graphs(data, cfg.dataset, split), output / f"{split}.pt",
                            build[split]["sha256"]) for split in ("train", "val"))
    kwargs = {"batch_size": cfg.batch_size, "pin_memory": cuda}
    train_loader = DataLoader(train, shuffle=True, generator=generator, **kwargs)
    val_loader = DataLoader(val, **kwargs)
    model = (Direct(cfg, direct["steps"], direct["threshold"], direct["kind"])
             if direct else Teacher(cfg)).to(device)
    opt, scheduler = optimization(model, cfg)
    history = []
    selected, selected_epoch = None, 0
    elapsed, peak = 0.0, 0
    done = False
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise ValueError("断点的提交、配置、种子、模式或环境不匹配")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        selected, selected_epoch = state["selected"], state["selected_epoch"]
        history, elapsed, peak = state["history"], state["elapsed"], state["peak"]
        done = state["done"]
        restore_rng(state["rng"], generator, device)

    while not done:
        epoch = len(history) + 1
        start = perf_counter()
        lr = opt.param_groups[0]["lr"]
        tr = epoch_pass(model, train_loader, cfg, device, opt)
        va = epoch_pass(model, val_loader, cfg, device)
        if cfg.plus:
            scheduler.step()
        else:
            scheduler.step(va["loss"])
        if (
            (not cfg.plus and not direct)
            or selected is None
            or va["score"] > history[selected_epoch - 1]["val_score"]
        ):
            selected_epoch = epoch
            selected = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        row = {
            "epoch": epoch,
            "lr": lr,
            "train_loss": tr["loss"],
            "train_score": tr["score"],
            "val_loss": va["loss"],
            "val_score": va["score"],
            "train_seconds": tr["seconds"],
            "val_seconds": va["seconds"],
        }
        history.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)
        elapsed += perf_counter() - start
        if cuda:
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        done = should_stop(cfg, epoch, opt.param_groups[0]["lr"], elapsed) if full else epoch >= 2
        atomic_save(
            {
                "meta": meta,
                "model": model.state_dict(),
                "optimizer": opt.state_dict(),
                "scheduler": scheduler.state_dict(),
                "selected": selected,
                "selected_epoch": selected_epoch,
                "rng": rng_state(generator, device),
                "history": history,
                "elapsed": elapsed,
                "peak": peak,
                "done": done,
            },
            checkpoint,
        )
        if not done and stop_after is not None and epoch >= stop_after:
            return None

    weights = folder / "teacher.pt"
    atomic_save(selected, weights)
    report = {
        **meta,
        "epochs": len(history),
        "selected_epoch": selected_epoch,
        "val_score": history[selected_epoch - 1]["val_score"],
        "parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "elapsed_seconds": elapsed,
        "peak_allocated_bytes": peak,
        "weights_file": weights.relative_to(output).as_posix(),
        "weights_sha256": sha256(weights),
        "history": history,
    }
    result.parent.mkdir(parents=True, exist_ok=True)
    if evaluate_test:
        # 只从已保存的选中权重评估一次。若评估中断，保留标记供人工复核。
        model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        if before_test is not None:
            before_test()
            _durable(checkpoint)
            _durable(weights)
        if d15 or direct:
            with claim.open("x", encoding="utf-8") as stream:
                json.dump({"commit": meta["commit"], "seed": seed, "variant": D15_VARIANT if d15 else direct,
                           "weights_sha256": report["weights_sha256"]}, stream)
        if before_test is not None:
            _durable(claim)
        test_loader = DataLoader(load_split(data, cfg.dataset, "test"), **kwargs)
        marker.touch(exist_ok=False)
        if before_test is not None:
            _durable(marker)
        # 另一个进程可能已在本次训练期间结束评估并释放标记。
        if result.exists():
            marker.unlink()
            raise FileExistsError(f"已有测试结果，拒绝再次评估 {key}")
        test = epoch_pass(model, test_loader, cfg, device)
        report.update(test_score=test["score"], test_loss=test["loss"])
        if d15 or direct:
            report["test_evaluations"] = 1
    tmp = result.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if before_test is not None:
        _durable(tmp)
    tmp.replace(result)
    if before_test is not None:
        _durable(result)
    if evaluate_test:
        marker.unlink()
        if before_test is not None:
            _durable(result.parent)
    return report
