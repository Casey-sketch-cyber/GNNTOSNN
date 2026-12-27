"""04j 的三个已启动任务。拒绝从头训练，所有检查在第一次新更新前完成。"""
import math
import time

import torch

import direct_guard as guard
from direct_export import read
from gin_dose import build
from gin_dose_train import deterministic
from gin_inputs import digest
from gin_learn import check_checkpoint, folders, job_meta, loaders, optimizer, parameters, validate
from gin_noise import require
from gin_recovery import JOBS, ORIGINAL, check_row, receipt
from gin_study import content_hash
from gnn2snn.teachers.engine import epoch_pass, should_stop
from gnn2snn.teachers.state import (atomic_save, restore_rng, rng_state, seed_all, sha256, versions)


def equal(x, y):
    if type(x) is not type(y):
        return False
    if isinstance(x, torch.Tensor):
        return x.dtype == y.dtype and torch.equal(x.cpu(), y.cpu())
    if isinstance(x, (tuple, list)):
        return len(x) == len(y) and all(equal(a, b) for a, b in zip(x, y))
    if isinstance(x, dict):
        return x.keys() == y.keys() and all(equal(x[k], y[k]) for k in x)
    return x == y


def finite(tensor, template):
    return (tensor.shape == template.shape and tensor.dtype == template.dtype
            and bool(torch.isfinite(tensor).all()))


def check_state(state, model, opt, scheduler, job, sizes):
    """只重放打乱和验证损失调度。不执行任何模型前向，也不按表现筛选。"""
    cfg = job.config()
    n_train, n_val = sizes
    history, shuffle = state["history"], state["shuffle"]
    epochs = len(history)
    require(0 < epochs <= cfg.epochs and len(shuffle) == epochs
            and (job.seed != 911 or epochs % 20 == 0), "前缀长度不符")
    best = max(history, key=lambda h: h["val_score"])
    require(best["epoch"] == state["selected_epoch"], "首优记录不符")
    elapsed = state["elapsed"]
    require(math.isfinite(elapsed) and elapsed >= sum(
        h["train_seconds"]+h["val_seconds"] for h in history), "原计时不符")
    stream = torch.Generator().manual_seed(job.seed)
    sampler = torch.utils.data.DataLoader(range(n_train), batch_size=cfg.batch_size,
                                          generator=stream, shuffle=True, collate_fn=lambda _: None)
    for index, h in enumerate(history, 1):
        require(set(h) == {"epoch", "lr", "train_loss", "train_score", "val_loss", "val_score",
                           "train_seconds", "val_seconds"} and h["epoch"] == index
                and all(math.isfinite(v) for v in h.values()) and h["lr"] == opt.param_groups[0]["lr"]
                and min(h["train_seconds"], h["val_seconds"], h["train_loss"], h["val_loss"]) >= 0,
                "逐轮指标或轮初学习率不符")
        for side, count in (("train", n_train), ("val", n_val)):
            score = h[side+"_score"]
            require(0 <= score <= 100 and abs(round(score*count/100)-score*count/100) < 1e-7,
                    "正确数与图数不符")
        scheduler.step(h["val_loss"])
        if index < epochs:
            require(not should_stop(cfg, index, opt.param_groups[0]["lr"], 0.), "越过停止条件")
        for _ in sampler:
            pass
        require(digest(stream.get_state()) == shuffle[index-1], "打乱前缀不符")
    require(equal(stream.get_state(), state["rng"]["shuffle"])
            and equal(scheduler.state_dict(), state["scheduler"]), "随机状态或调度器不符")
    saved = state["optimizer"]
    group, = saved["param_groups"]
    require(equal(saved["param_groups"], opt.state_dict()["param_groups"])
            and set(saved["state"]) == set(group["params"])
            and state["done"] is should_stop(cfg, epochs, group["lr"], elapsed), "优化器或停训条件不符")
    for i, param in zip(group["params"], model.parameters(), strict=True):
        item = saved["state"][i]
        require(set(item) == {"step", "exp_avg", "exp_avg_sq"}
                and item["step"].item() == epochs*len(sampler)
                and finite(item["exp_avg"], param) and finite(item["exp_avg_sq"], param)
                and bool((item["exp_avg_sq"] >= 0).all()), "Adam 状态错误")
    template = model.state_dict()
    for label in ("best", "model"):
        require(template.keys() == state[label].keys()
                and all(finite(state[label][k], v) for k, v in template.items()), "模型状态错误")
    if state["selected_epoch"] == epochs:
        require(equal(state["best"], dict(state["model"])), "最佳状态无法复核")


def prepare(job, root, reg, device, datasets, anchor):
    """只加载固定摘要的原始副本，不接受其他断点。"""
    folder, output = folders(root, job)
    checkpoint = folder/"last.pt"
    require(job in JOBS and reg["commit"] == ORIGINAL and not output.exists()
            and not (root/"reload"/output.name).exists() and not output.with_suffix(".pending").exists()
            and set(folder.iterdir()) == {checkpoint} and checkpoint.resolve(strict=True) == checkpoint
            and sha256(checkpoint) == anchor["last"][job.key], "续接对象或指纹错误")
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    cfg = job.config()
    cuda = device.type == "cuda"
    seed_all(job.seed)
    stream = torch.Generator().manual_seed(job.seed)
    train, val = loaders(*datasets, cfg, stream, cuda)
    model = build(job, cfg)
    count, params = parameters(model)
    model.to(device)
    opt, scheduler = optimizer(model, cfg)
    meta = dict(**job_meta(job, ORIGINAL), parameters=count, init=params, versions=versions(),
                registration=content_hash(reg), inner_split=reg["data"]["seed"],
                device=torch.cuda.get_device_name(device) if cuda else "cpu")
    require(set(state) == {"meta", "history", "windows", "shuffle", "elapsed", "peak", "done",
                           "model", "optimizer", "scheduler", "rng", "selected_epoch", "best"}
            and meta == state["meta"] and meta["versions"] == reg["versions"]
            and (not cuda or state["peak"] > 0)
            and (state["rng"]["cuda"] is not None) == cuda, "断点元数据不符")
    (card, begin, end), = state["windows"]
    require(card == 0 and reg["start_ns"] <= begin < end <= int(anchor["failed_ns"]), "原窗不符")
    check_state(state, model, opt, scheduler, job, tuple(map(len, datasets)))
    peers = [read(f) for f in (root/"training").glob("*-s"+str(job.seed)+".json")]
    require(len(peers) == 11 and all(r["shuffle"][:len(state["shuffle"])] ==
            state["shuffle"][:len(r["shuffle"])] for r in peers)
            and {r["init"] for r in peers if r["key"].startswith("gcn-")} == {meta["init"]},
            "原同编号轨迹与初值不符")
    model.load_state_dict(state["model"], strict=True)
    opt.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    restore_rng(state["rng"], stream, device)
    require(equal(rng_state(stream, device), state["rng"]), "随机流还原不符")
    return state, model, opt, scheduler, stream, train, val


def resume(job, root, reg, device, bundle, stamp):
    """沿用原循环和原子保存格式。已终止的断点只收尾，保持原文件不动。"""
    state, model, opt, scheduler, stream, train, val = bundle
    cfg = job.config()
    card, cuda = 0, device.type == "cuda"
    folder, output = folders(root, job)
    checkpoint, best_file = folder/"last.pt", folder/"best.pt"
    info = receipt(state, stamp, job)
    require(sha256(checkpoint) == info["pre_resume_last_sha256"]
            and not best_file.exists() and not output.exists(), "原断点变化或重复收尾")
    meta, best, best_epoch = state["meta"], state["best"], state["selected_epoch"]
    history, shuffle, windows = list(state["history"]), list(state["shuffle"]), list(state["windows"])
    elapsed, peak, done = state["elapsed"], state["peak"], state["done"]
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    if not done:
        windows.append([card, time.time_ns(), None])
    restore_rng(state["rng"], stream, device)
    while not done:
        epoch = len(history) + 1
        tic = time.perf_counter()
        rate = opt.param_groups[0]["lr"]
        tr = epoch_pass(model, train, cfg, device, opt)
        with deterministic(model, device):
            va = epoch_pass(model, val, cfg, device)
        scheduler.step(va["loss"])
        if best is None or va["score"] > history[best_epoch - 1]["val_score"]:
            best_epoch = epoch
            best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        history.append(dict(epoch=epoch, lr=rate, train_loss=tr["loss"], train_score=tr["score"],
                            val_loss=va["loss"], val_score=va["score"],
                            train_seconds=tr["seconds"], val_seconds=va["seconds"]))
        elapsed += time.perf_counter() - tic
        if cuda:
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        done = should_stop(cfg, epoch, opt.param_groups[0]["lr"], elapsed)
        shuffle.append(digest(stream.get_state()))
        windows[-1][-1] = time.time_ns()
        atomic_save(dict(meta=meta, history=history, windows=windows, shuffle=shuffle,
                         elapsed=elapsed, peak=peak, done=done, model=model.state_dict(),
                         optimizer=opt.state_dict(), scheduler=scheduler.state_dict(),
                         rng=rng_state(stream, device), selected_epoch=best_epoch,
                         best=best), checkpoint)
        if epoch % 20 == 0:
            if cuda:
                require(guard.check_card()["card"] == card, "卡号变化")
    atomic_save(best, best_file)
    for path in (checkpoint, best_file):
        guard.sync_file(path)
    guard.sync_dir(folder)
    row = dict(**meta, epochs=len(history), history=history, shuffle=shuffle,
               elapsed_seconds=elapsed, peak_bytes=peak, selected_epoch=best_epoch,
               val_score=history[best_epoch-1]["val_score"], card=card, windows=windows,
               weights_file=best_file.relative_to(root).as_posix(), weights_sha256=sha256(best_file),
               last_sha256=sha256(checkpoint), recovery=info)
    check_row(row, stamp)
    check_checkpoint(folder, row)
    if cuda:
        validate(row, job, ORIGINAL)
    guard.write_record(output, row)
