"""直接训练的记录审计。只读取结果、配置和可选的服务器断点，不加载图。"""

import hashlib
import json
import math
import re
from dataclasses import asdict
from pathlib import Path

import torch

from gnn2snn.graphs.archives import ARCHIVES
from gnn2snn.graphs.datasets import SPLIT_SEED
from gnn2snn.teachers.state import sha256

from .network import Direct

TUNING_COMMIT = "c10dca2ca601277ec264184b390c317d8640969c"


def check_identity(row, path, cfg, seed, commit, *, lr=None):
    digest = hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    fields = dict(commit=commit, seed=seed, config_path=path.as_posix(), config_sha256=digest,
                  config={**asdict(cfg), "lr": cfg.lr if lr is None else lr},
                  batch_size=cfg.batch_size, metric="accuracy_percent", split_seed=SPLIT_SEED,
                  archive_sha256=ARCHIVES[cfg.dataset][1], gpu="NVIDIA RTX 6000D")
    for name, value in fields.items():
        if row.get(name) != value:
            raise ValueError(f"{path} 字段不符：{name}")
    if not all(row["versions"].get(k) for k in ("torch", "torch_geometric", "spikingjelly", "cuda")):
        raise ValueError(f"{path} 缺少软件版本")


def check_history(row, cfg, lr, limit, warmup):
    """独立重放余弦或验证损失调度，检查停止条件和首次最佳轮。"""
    history = row["history"]
    if not history or len(history) != row["epochs"] or len(history) > limit:
        raise ValueError("训练轮数不符")
    best, bad, rate = math.inf, 0, lr
    for i, h in enumerate(history):
        if (set(h) != {"epoch", "lr", "train_loss", "train_score", "val_loss", "val_score",
                       "train_seconds", "val_seconds"} or h["epoch"] != i + 1
                or not all(math.isfinite(x) for x in h.values())
                or any(not 0 <= h[k] <= 100 for k in ("train_score", "val_score"))
                or min(h["train_seconds"], h["val_seconds"]) < 0):
            raise ValueError("逐轮指标不符")
        if cfg.plus:
            if i < warmup:
                rate = lr * max(1e-6, i / warmup)
            else:
                rate = lr * (1 + math.cos(math.pi * (i - warmup) / (limit - warmup))) / 2
        if not math.isclose(h["lr"], rate, abs_tol=1e-15, rel_tol=1e-12):
            raise ValueError(f"第 {i+1} 轮学习率不符")
        if not cfg.plus:
            if h["val_loss"] < best * (1 - 1e-4):
                best, bad = h["val_loss"], 0
            else:
                bad += 1
                if bad > 10:
                    rate /= 2
                    bad = 0
            if rate < 1e-5 and i+1 != len(history):
                raise ValueError("停止后仍有训练记录")
    elapsed = row["elapsed_seconds"]
    if not math.isfinite(elapsed) or elapsed < sum(
            h["train_seconds"] + h["val_seconds"] for h in history):
        raise ValueError("训练总耗时不符")
    if len(history) < limit and (cfg.plus or (rate >= 1e-5 and elapsed < 12 * 3600)):
        raise ValueError("提前停止")
    selected = max(history, key=lambda h: h["val_score"])
    if selected["epoch"] != row["selected_epoch"] or selected["val_score"] != row["val_score"]:
        raise ValueError("未选择第一次达到验证最高分的权重")


def check_report(row, path, cfg, seed, setting, *, tuning, commit):
    """逐项核对 JSON。调参不允许出现任何测试指标。"""
    limit = 50 if tuning and cfg.plus else cfg.epochs
    warmup = 1 if tuning and cfg.plus else cfg.warmup
    lr = cfg.lr * setting["factor"]
    key = Path(cfg.dataset) / cfg.model / f"seed{seed}" / f"T{setting['steps']}"
    check_identity(row, path, cfg, seed, commit, lr=lr)
    fields = dict(mode="full", tuning=tuning, direct=setting, selection="best_validation",
                  epochs_limit=limit, warmup=warmup,
                  weights_file=(Path("full")/key/"teacher.pt").as_posix())
    for name, value in fields.items():
        if row.get(name) != value:
            raise ValueError(f"{key} 字段不符：{name}")
    if row["parameters"] <= 0 or row["peak_allocated_bytes"] <= 0:
        raise ValueError("训练规模记录不符")
    if not re.fullmatch(r"[0-9a-f]{64}", row["weights_sha256"]):
        raise ValueError(f"{key} 权重哈希格式不符")
    if tuning:
        if any(k.lower().startswith("test") for k in row):
            raise ValueError("调参记录出现测试字段")
    elif (row.get("test_evaluations") != 1 or not 0 <= row["test_score"] <= 100
          or not math.isfinite(row["test_loss"])):
        raise ValueError(f"{key} 正式评测记录不符")
    check_history(row, cfg, lr, limit, warmup)


def check_files(work, row, cfg):
    """只在服务器运行。核验断点、权重以及相邻的单次测试凭据。"""
    w = work / row["weights_file"]
    ckpt, claim = w.with_name("checkpoint.pt"), w.with_name("test-claim.json")
    if sha256(w) != row["weights_sha256"]:
        raise ValueError("权重校验失败")
    if row["tuning"]:
        if claim.exists():
            raise ValueError("调参出现测试凭据")
    else:
        expected = dict(commit=row["commit"], seed=row["seed"], variant=row["direct"],
                        weights_sha256=row["weights_sha256"])
        if json.loads(claim.read_bytes()) != expected:
            raise ValueError("单次评测凭据不符")
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    if (not state["done"] or state["history"] != row["history"]
            or state["elapsed"] != row["elapsed_seconds"] or state["peak"] != row["peak_allocated_bytes"]
            or state["selected_epoch"] != row["selected_epoch"]
            or any(row[k] != v for k, v in state["meta"].items())):
        raise ValueError("末轮断点与报告不符")
    wdict = torch.load(w, map_location="cpu", weights_only=True)
    if (wdict.keys() != state["selected"].keys()
            or not all(torch.equal(v, state["selected"][k]) and torch.isfinite(v).all()
                       for k, v in wdict.items())):
        raise ValueError("选中权重与断点不符")
    h = row["direct"]
    model = Direct(cfg, h["steps"], h["threshold"], h["kind"])
    model.load_state_dict(wdict, strict=True)
    if sum(p.numel() for p in model.parameters() if p.requires_grad) != row["parameters"]:
        raise ValueError("参数量不符")
