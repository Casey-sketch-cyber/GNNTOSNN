"""04e 成对训练。只用训练和验证；确认权重另交一次性评测。"""
import hashlib
import time
from dataclasses import asdict
from pathlib import Path

import torch

import direct_guard as guard
from direct_export import read
from gin_inputs import DATASET, devdata, digest, make_loader, packed
from gin_study import Job
from gnn2snn.direct_train.network import Direct
from gnn2snn.direct_train.records import check_history
from gnn2snn.graphs.archives import ARCHIVES
from gnn2snn.graphs.datasets import SPLIT_SEED
from gnn2snn.teachers import Teacher
from gnn2snn.teachers.engine import epoch_pass, optimization, should_stop
from gnn2snn.teachers.state import atomic_save, restore_rng, rng_state, seed_all, sha256, versions


def network(job, cfg):
    if job.steps:
        return Direct(cfg, job.steps, job.params.threshold, "IF")
    return Teacher(cfg)


def optimizer(model, cfg):
    opt, scheduler = optimization(model, cfg)
    if not cfg.plus:
        # 标准档保留原 Adam 和调度，只放开其耦合 L2 参数。
        for group in opt.param_groups:
            group["weight_decay"] = cfg.weight_decay
    return opt, scheduler


def parameters(model):
    state = hashlib.sha256()
    count = 0
    for name, value in model.named_parameters():
        if value.requires_grad:
            state.update(name.encode())
            state.update(value.detach().contiguous().cpu().numpy().tobytes())
            count += value.numel()
    return count, state.hexdigest()


def job_meta(job: Job, commit):
    cfg = job.config()
    return dict(commit=commit, key=job.key, job=asdict(job), stage=job.stage,
                params=asdict(job.params), config=asdict(cfg), batch_size=cfg.batch_size,
                epochs_limit=cfg.epochs, warmup=cfg.warmup, split_seed=SPLIT_SEED,
                archive_sha256=ARCHIVES[DATASET][1], selection="first_best_validation",
                config_sha256=hashlib.sha256(job.config_path.read_bytes().replace(b"\r\n", b"\n")).hexdigest())


def validate(row, job, commit):
    cfg = job.config()
    for field, value in job_meta(job, commit).items():
        if row.get(field) != value:
            raise ValueError(f"{job.key} 来源不匹配 {field}")
    if any(key.lower().startswith("test") for key in row):
        raise ValueError("训练记录不能含测试信息")
    check_history(row, cfg, cfg.lr, cfg.epochs, cfg.warmup)
    if (row["parameters"] <= 0 or len(row["weights_sha256"]) != 64
            or row["weights_file"] != f"models/{job.key}/best.pt"
            or row["device"] != "NVIDIA RTX 6000D" or row["peak_bytes"] <= 0
            or row["card"] not in (0, 1) or not row["windows"]
            or any(len(w) != 3 or w[0] not in (0, 1) or not 0 < w[1] < w[2] for w in row["windows"])):
        raise ValueError("硬件、时段或权重信息不符")
    return row


def read_row(root, job, commit):
    return validate(read(root / "training" / (job.key + ".json")), job, commit)


def check_checkpoint(folder, row):
    path = folder / "best.pt"
    state = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
    if (not state["done"] or state["history"] != row["history"]
            or state["selected_epoch"] != row["selected_epoch"]
            or state["elapsed"] != row["elapsed_seconds"] or state["windows"] != row["windows"]
            or state["peak"] != row["peak_bytes"] or state["shuffle"] != row["shuffle"]
            or state["windows"][-1][0] != row["card"]
            or any(row[k] != v for k, v in state["meta"].items())
            or sha256(path) != row["weights_sha256"]):
        raise ValueError("断点、标识或权重哈希错误")
    selected = torch.load(path, map_location="cpu", weights_only=True)
    if (set(selected) != set(state["best"]) or not all(
            torch.equal(v, state["best"][k]) and torch.isfinite(v).all()
            for k, v in selected.items())):
        raise ValueError("选中权重与终轮断点不符")
    return selected


def folders(root, job):
    return root / "models" / job.key, root / "training" / (job.key + ".json")


def loaders(train, val, cfg, stream, cuda):
    return (make_loader(train, cfg.batch_size, stream, pin=cuda),
            make_loader(val, cfg.batch_size, pin=cuda))


def learn(job, root: Path, commit, device, card, datasets, *, pause=None, build=network):
    folder, output = folders(root, job)
    if output.exists():
        check_checkpoint(folder, read_row(root, job, commit))
        print("complete, skipped", job.key, flush=True)
        return
    if (output.with_suffix(".pending").exists() or folder.is_symlink() or
            (folder.exists() and not (folder / "last.pt").is_file())):
        raise RuntimeError("已有不完整目录，停止待复核")
    checkpoint = folder / "last.pt"
    resume = checkpoint.is_file()
    folder.mkdir(mode=0o700, parents=True, exist_ok=resume)
    cfg = job.config()
    cuda = device.type == "cuda"
    seed_all(job.seed)
    stream = torch.Generator().manual_seed(job.seed)
    train, val = loaders(*datasets, cfg, stream, cuda)
    model = build(job, cfg)
    count, params = parameters(model)
    model.to(device)
    opt, scheduler = optimizer(model, cfg)
    meta = dict(**job_meta(job, commit), parameters=count, init=params, versions=versions(),
                device=torch.cuda.get_device_name(device) if cuda else "cpu")
    best, best_epoch = None, 0
    history, windows, shuffle = [], [], []
    elapsed, peak, done = 0., 0, False
    if resume:
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["meta"] != meta:
            raise ValueError("代码、配方、环境、种子或初始参数与断点不符")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        history, windows, shuffle = state["history"], state["windows"], state["shuffle"]
        best, best_epoch = state["best"], state["selected_epoch"]
        elapsed, peak, done = state["elapsed"], state["peak"], state["done"]
        restore_rng(state["rng"], stream, device)
        del state
    if cuda:
        torch.cuda.reset_peak_memory_stats(device)
    if not done:
        windows.append([card, time.time_ns(), None])
    print("start", job.key, "after", len(history), "epochs", flush=True)
    while not done:
        epoch = len(history) + 1
        tic = time.perf_counter()
        rate = opt.param_groups[0]["lr"]
        tr = epoch_pass(model, train, cfg, device, opt)
        va = epoch_pass(model, val, cfg, device)
        if cfg.plus:
            scheduler.step()
        else:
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
        print("progress", job.key, epoch, round(tr["seconds"]+va["seconds"], 3), flush=True)
        if pause == epoch and not done:
            return
    best_file = folder / "best.pt"
    if not best_file.exists():
        atomic_save(best, best_file)
    for f in (checkpoint, best_file):
        guard.sync_file(f)
    guard.sync_dir(folder)
    row = dict(**meta, epochs=len(history), history=history, shuffle=shuffle,
               elapsed_seconds=elapsed, peak_bytes=peak, selected_epoch=best_epoch,
               val_score=history[best_epoch-1]["val_score"], card=windows[-1][0], windows=windows,
               weights_file=best_file.relative_to(root).as_posix(), weights_sha256=sha256(best_file))
    check_checkpoint(folder, row)
    if cuda:
        validate(row, job, commit)
    guard.write_record(output, row)
    print("complete", job.key, len(history), "epochs", flush=True)


def data_pair(data):
    return tuple(packed(devdata(data, split)) for split in ("train", "val"))
