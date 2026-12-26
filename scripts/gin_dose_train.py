"""04j · 标准档保留 04e 的训练、调度、选轮与断点格式，评估独立使用确定性开关。"""
from contextlib import contextmanager
import os
import time

import numpy as np
import torch

import direct_guard as guard
from gin_dose import build
from gin_inputs import digest, make_loader
from gin_learn import (check_checkpoint, folders, job_meta, loaders, optimizer, parameters,
                       read_row, validate)
from gin_mech_probe import packed_bits
from gin_noise import require
from gin_study import content_hash, validation_count
from gnn2snn.teachers.engine import epoch_pass, should_stop
from gnn2snn.teachers.state import atomic_save, rng_state, seed_all, sha256, versions


@contextmanager
def deterministic(model, device):
    cuda = device.type == "cuda"
    require(not cuda or os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "CUDA 配置错误")
    previous = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    bn, bench = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    training = model.training
    with torch.random.fork_rng(devices=[device] if cuda else []):
        try:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
            model.eval()
            yield
        finally:
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = bn, bench
            torch.use_deterministic_algorithms(previous, warn_only=warn)
            model.train(training)


def learn(job, root, registration, device, card, datasets, *, builder=build):
    """只从头开跑一次，每轮落盘，故障保留现场。无覆盖、跳过或自动重试入口。"""
    commit = registration["commit"]
    folder, output = folders(root, job)
    require(not output.exists() and not output.with_suffix(".pending").exists(), "训练已登记")
    folder.mkdir(mode=0o700, parents=True, exist_ok=False)
    cfg = job.config()
    cuda = device.type == "cuda"
    seed_all(job.seed)
    stream = torch.Generator().manual_seed(job.seed)
    train, val = loaders(*datasets, cfg, stream, cuda)
    model = builder(job, cfg)
    count, params = parameters(model)
    model.to(device)
    opt, scheduler = optimizer(model, cfg)
    meta = dict(**job_meta(job, commit), parameters=count, init=params, versions=versions(),
                registration=content_hash(registration), inner_split=registration["data"]["seed"],
                device=torch.cuda.get_device_name(device) if cuda else "cpu")
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    best, best_epoch, elapsed, peak = None, 0, 0., 0
    history, shuffle, windows = [], [], [[card, time.time_ns(), None]]
    checkpoint, best_file = folder/"last.pt", folder/"best.pt"
    print("start", job.key, flush=True)
    while True:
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
            print("progress", job.key, epoch, round(tr["seconds"]+va["seconds"], 3), flush=True)
        if done:
            break
    atomic_save(best, best_file)
    for path in (checkpoint, best_file):
        guard.sync_file(path)
    guard.sync_dir(folder)
    row = dict(**meta, epochs=len(history), history=history, shuffle=shuffle,
               elapsed_seconds=elapsed, peak_bytes=peak, selected_epoch=best_epoch,
               val_score=history[best_epoch-1]["val_score"], card=card, windows=windows,
               weights_file=best_file.relative_to(root).as_posix(), weights_sha256=sha256(best_file),
               last_sha256=sha256(checkpoint))
    check_checkpoint(folder, row)
    if cuda:
        validate(row, job, commit)
    guard.write_record(output, row)
    print("complete", job.key, len(history), "epochs", flush=True)


def restore(root, job, reg, device, card, *, builder=build):
    row = read_row(root, job, reg["commit"])
    folder, _ = folders(root, job)
    require(row["registration"] == content_hash(reg) and row["versions"] == reg["versions"]
            and row["inner_split"] == reg["data"]["seed"] and row["card"] == card
            and row["last_sha256"] == sha256(folder/"last.pt"), "重载凭据不符")
    state = check_checkpoint(folder, row)
    seed_all(job.seed)
    model = builder(job, job.config())
    require(parameters(model) == (row["parameters"], row["init"]), "重建初值错误")
    model.load_state_dict(state, strict=True)
    return row, model.eval().to(device), state


@torch.no_grad()
def predict(model, items, device):
    loader = make_loader(items, 128, pin=device.type == "cuda")
    pieces = []
    with deterministic(model, device):
        for batch in loader:
            batch = batch.to(device, non_blocking=True)
            logits = model(batch)
            require(torch.isfinite(logits).all().item(), "评估非有限")
            pieces.append((logits.argmax(-1) == batch.y.reshape(-1)).cpu().numpy())
    result = np.concatenate(pieces)
    require(result.shape == (len(items),), "评估图数有误")
    return result


def check_state(model, state):
    current = model.state_dict()
    require(current.keys() == state.keys() and all(torch.equal(v.cpu(), state[k])
                                                  for k, v in current.items()), "评估改变参数或 BN")


def replay(root, job, reg, device, card, datasets, *, builder=build):
    train, val = datasets
    row, model, state = restore(root, job, reg, device, card, builder=builder)
    observed = int(predict(model, val, device).sum())
    require(observed == validation_count(row["val_score"]), job.key+" 的 V 正确数不吻合")
    train_count = int(predict(model, train, device).sum())
    check_state(model, state)
    guard.write_record(root/"reload"/(job.key+".json"),
                       dict(key=job.key, training=content_hash(row), weights=row["weights_sha256"],
                            epoch=row["selected_epoch"], val=observed, train=train_count, card=card))


def holdout(root, job, reg, device, card, items, frozen_hash, *, builder=build):
    """写独占开始凭据后只评一次。结束前不打印或交还任何分数。"""
    row, model, state = restore(root, job, reg, device, card, builder=builder)
    entry = dict(key=job.key, frozen=frozen_hash, training=content_hash(row),
                 weights=row["weights_sha256"], epoch=row["selected_epoch"], card=card,
                 start_ns=time.time_ns())
    guard.write_record(root/"opened"/(job.key+".json"), entry)
    hits = predict(model, items, device)
    check_state(model, state)
    guard.write_record(root/"holdout"/(job.key+".json"),
                       dict(**entry, correct=int(hits.sum()), bitmap=packed_bits(hits),
                            done_ns=time.time_ns()))
