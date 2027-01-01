"""04p 每个命令仅负责一个编号。保留逐轮原子断点，显式允许原编号原卡恢复。"""
import argparse
import fcntl
import gc
import os
from pathlib import Path
import shutil
import time

import torch

from batch_packed import synthetic
from direct_export import read
from direct_guard import write_record
from gin_dose_budget import configure
from gin_dose_train import check_state, deterministic, predict
from gin_inputs import digest, packed
from gin_learn import check_checkpoint, folders, job_meta, loaders, optimizer, parameters, read_row
from gin_mech_probe import packed_bits
from gin_noise import require
from gin_study import content_hash, validation_count
from gnn2snn.teachers.engine import epoch_pass, should_stop
from gnn2snn.teachers.state import atomic_save, restore_rng, rng_state, seed_all, sha256, versions
from if_scale_guard import check_device, sample
from layer_data import load, project, source
from layer_heads import Job, SEEDS, TAGS, build


def ready(card, root, seed, epoch):
    """他人运行时仅在低负载共用。只保留压力统计，等待不计入训练。"""
    check_device(card)
    require(shutil.disk_usage(root).free > 8*2**30, "剩余空间不足")
    for i in range(240):
        if (root/"pause").exists():
            raise RuntimeError("人工暂停，保留最近断点")
        try:
            obs = sample(card)
        except (OSError, ValueError):
            if i >= 3:
                raise
            time.sleep(2)
            continue
        if obs["free"] >= 16*1024 and obs["loads"] <= 8192 and obs["sm"] <= 25:
            return
        with (root/f"load-{seed}.txt").open("a") as handle:
            print(time.time_ns(), card, epoch, obs, file=handle)
        time.sleep(60)
    raise RuntimeError("持续繁忙，等待手动恢复")


def fit(root, reg, job, data, device, card, resume):
    folder, report = folders(root, job)
    cfg = job.config()
    seed_all(job.seed)
    stream = torch.Generator().manual_seed(job.seed)
    train, val = loaders(*data, cfg, stream, device.type == "cuda")
    net = build(job, cfg)
    count, init = parameters(net)
    require(reg["initial"][job.key] == dict(parameters=count, init=init), "初始值变化")
    net.to(device)
    opt, lr = optimizer(net, cfg)
    meta = dict(**job_meta(job, reg["commit"]), init=init, parameters=count,
                versions=versions(), registration=content_hash(reg),
                device=torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu")
    checkpoint, best_file = folder/"last.pt", folder/"best.pt"
    history, windows, shuffle = [], [], []
    best, selected, peak, elapsed, done = None, 0, 0, 0., False
    if folder.exists():
        require(resume and checkpoint.is_file() and not report.exists(), "不覆盖旧训练")
        last = torch.load(checkpoint, weights_only=True, map_location="cpu")
        require(last["meta"] == meta and last["windows"][-1][0] == card, "恢复对象不一致")
        net.load_state_dict(last["model"])
        opt.load_state_dict(last["optimizer"])
        lr.load_state_dict(last["scheduler"])
        restore_rng(last["rng"], stream, device)
        history, windows, shuffle = last["history"], last["windows"], last["shuffle"]
        best, selected = last["best"], last["selected_epoch"]
        peak, elapsed, done = last["peak"], last["elapsed"], last["done"]
        del last
    else:
        folder.mkdir(mode=0o700, parents=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    if not done:
        windows.append([card, time.time_ns(), None])
    print("start", job.key, len(history), flush=True)
    while not done:
        epoch = len(history)+1
        if device.type == "cuda" and epoch % 10 == 0:
            ready(card, root, job.seed, epoch)
        t = time.perf_counter()
        rate = opt.param_groups[0]["lr"]
        tr = epoch_pass(net, train, cfg, device, opt)
        with deterministic(net, device):
            va = epoch_pass(net, val, cfg, device)
        lr.step(va["loss"])
        if best is None or va["score"] > history[selected-1]["val_score"]:
            selected = epoch
            best = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        history.append(dict(epoch=epoch, lr=rate, train_loss=tr["loss"], train_score=tr["score"],
                            val_loss=va["loss"], val_score=va["score"],
                            train_seconds=tr["seconds"], val_seconds=va["seconds"]))
        elapsed += time.perf_counter()-t
        if device.type == "cuda":
            peak = max(peak, torch.cuda.max_memory_allocated(device))
        done = should_stop(cfg, epoch, opt.param_groups[0]["lr"], elapsed)
        shuffle.append(digest(stream.get_state()))
        windows[-1][-1] = time.time_ns()
        atomic_save(dict(meta=meta, history=history, windows=windows, shuffle=shuffle,
                         elapsed=elapsed, peak=peak, done=done, model=net.state_dict(),
                         optimizer=opt.state_dict(), scheduler=lr.state_dict(),
                         rng=rng_state(stream, device), selected_epoch=selected, best=best),
                    checkpoint)
        if epoch % 10 == 0:
            print("epoch", job.key, epoch, round(tr["seconds"]+va["seconds"], 2), flush=True)
    if not best_file.exists():
        atomic_save(best, best_file)
    row = dict(**meta, epochs=len(history), history=history, shuffle=shuffle,
               elapsed_seconds=elapsed, peak_bytes=peak, selected_epoch=selected,
               val_score=history[selected-1]["val_score"], card=card, windows=windows,
               weights_file=best_file.relative_to(root).as_posix(), weights_sha256=sha256(best_file),
               last_sha256=sha256(checkpoint))
    check_checkpoint(folder, row)
    write_record(report, row)


def reload_model(root, reg, job, data, device, card):
    row = read_row(root, job, reg["commit"])
    folder, _ = folders(root, job)
    require(row["registration"] == content_hash(reg) and row["card"] == card
            and row["last_sha256"] == sha256(folder/"last.pt"), "重载登记异常")
    state = check_checkpoint(folder, row)
    seed_all(job.seed)
    model = build(job, job.config())
    require(parameters(model) == (row["parameters"], row["init"]), "模型重建不符")
    model.load_state_dict(state)
    model.eval().to(device)
    bits = predict(model, data[1], device)
    require(int(bits.sum()) == validation_count(row["val_score"]), "重载 V 整数不符")
    tr = int(predict(model, data[0], device).sum())
    check_state(model, state)
    write_record(root/"reload"/(job.key+".json"),
                 dict(key=job.key, training=content_hash(row), weights=row["weights_sha256"],
                      epoch=row["selected_epoch"], val=int(bits.sum()), train=tr,
                      bitmap=packed_bits(bits), card=card))
    print("reloaded", job.key, row["epochs"], flush=True)


def trial(seed, device):
    """合成图上训练及确定性重放，每路覆盖 GCN、GIN 两种 IF。"""
    data = packed(synthetic(256, 211))
    batch = data(list(range(128))).to(device)
    out = {}
    for tag in ("IM", "IT", "GI", "ZL", "RSa"):
        job = Job(tag, seed)
        seed_all(seed)
        net = build(job, job.config()).to(device)
        opt, _ = optimizer(net, job.config())
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(4):
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(net(batch), batch.y.reshape(-1))
            loss.backward()
            require(all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters()),
                    "梯度异常")
            opt.step()
        with deterministic(net, device), torch.no_grad():
            first = net(batch)
            require(torch.isfinite(first).all() and torch.equal(first, net(batch)), "复位不符")
        out[tag] = torch.cuda.max_memory_allocated(device)
        del net, opt, loss, first
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("phase", choices=["trial", "train"])
    parser.add_argument("seed", type=int, choices=SEEDS)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    root = project()
    head = source()
    seed = args.seed
    card, lane = (seed-SEEDS[0]) % 2, (seed-SEEDS[0])//2
    with (root/f"lane-{seed}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        ready(card, root, seed, 0)
        device = configure(card, lane)
        dest = root/f"trial-{seed}.json"
        if args.phase == "trial":
            require(not dest.exists(), "已经预检")
            write_record(dest, dict(commit=head, card=card, seed=seed, peaks=trial(seed, device)))
            print("trial passed", seed)
            return
        require(all(read(root/f"trial-{s}.json")["commit"] == head for s in SEEDS), "预检不全")
        reg, data = load()
        for tag in TAGS:
            job = Job(tag, seed)
            record = root/"reload"/(job.key+".json")
            if record.exists():
                require(args.resume and read(record)["training"] ==
                        content_hash(read_row(root, job, head)), "不能覆盖或跳过旧记录")
                continue
            ready(card, root, seed, 0)
            if not folders(root, job)[1].exists():
                fit(root, reg, job, data, device, card, args.resume)
            else:
                require(args.resume, "原训练已完成，需要明确重载")
            reload_model(root, reg, job, data, device, card)
            gc.collect()
            torch.cuda.empty_cache()
        write_record(root/f"complete-{seed}.json", dict(commit=head, seed=seed, tags=list(TAGS)))


if __name__ == "__main__":
    main()
