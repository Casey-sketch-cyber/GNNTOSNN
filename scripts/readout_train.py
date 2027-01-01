"""04o 沿用 04n 的轨迹、选轮、单卡暂停和同卡重载。"""
import time

import torch

import direct_guard as guard
from gin_dose_train import deterministic, replay
from gin_inputs import digest
from gin_learn import (check_checkpoint, folders, job_meta, loaders, parameters, read_row, validate)
from gin_noise import require
from gin_study import content_hash
from gnn2snn.teachers.engine import epoch_pass, should_stop
from gnn2snn.teachers.state import atomic_save, rng_state, seed_all, sha256, versions
from if_scale_guard import can_run, paused
from gin_learn import optimizer
from readout_model import build


def one(job, root, reg, device, card, datasets):
    require(not (root/"failed").exists() and not (root/"frozen.json").exists()
            and (root.parent/"data/W.pt").stat().st_mode & 0o777 == 0, "运行异常或已冻结")
    if not can_run(root, card, job, [], reg, "start"):
        return False
    if not learn(job, root, reg, device, card, datasets):
        return False
    history = read_row(root, job, reg["commit"])["history"]
    if not can_run(root, card, job, history, reg, "reload"):
        return False
    replay(root, job, reg, device, card, datasets, builder=build)
    print("reloaded", job.key, flush=True)
    return can_run(root, card, job, history, reg, "end")


def learn(job, root, registration, device, card, datasets, *, resource=can_run):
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
    model = build(job, cfg)
    count, params = parameters(model)
    model.to(device)
    opt, scheduler = optimizer(model, cfg)
    require(params == registration['initial'][job.key], '训练初值未登记')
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
        require(len({g['lr'] for g in opt.param_groups}) == 1, '学习率不同步')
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
                resource(root, card, job, history, registration, "epoch")
            print("progress", job.key, epoch, round(tr["seconds"]+va["seconds"], 3), flush=True)
        if done:
            break
        if paused(root, card):
            return False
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
    return True
