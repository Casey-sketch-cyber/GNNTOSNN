"""04m H 封存之后只读新模型和 T 前 512 张。每个类别的偏置明细只留服务器。"""
import math
import time

import torch

import direct_guard as guard
from direct_export import read
from gcn_scale import activations, build, jobs
from gin_dose import for_card
from gin_dose_audit import directory
from gin_dose_data import checked
from gin_dose_train import check_state, deterministic, restore
from gin_noise import require
from gin_noise_sources import lf

NAMES = ("block1", "block2", "block3", "block4", "head.1", "head.3")


@torch.no_grad()
def measure(job, model, items, device):
    """逐层按位置×通道计数，图级分数按图分别算十类的总体标准差。"""
    counters = [[0, 0, 0] for _ in NAMES]
    handles, outputs = [], []
    raw, effective = [], []

    def hook(counter):
        def record(module, args, x):
            if job.steps:
                require(x.ndim == 3 and x.size(0) == 8 and ((x == 0) | (x == 1)).all().item(),
                        "IF 输出并非八步二值")
                v = x.mean(0)
            else:
                v = x
            require(v.ndim == 2 and torch.isfinite(v).all().item(), "激活维度或数值异常")
            counter[0] += v.numel()
            counter[1] += int((v == 0).sum())
            if job.kind != "a":
                counter[2] += int((v == 1).sum())
        return record

    try:
        for layer, counts in zip(activations(model), counters, strict=True):
            handles.append(layer.register_forward_hook(hook(counts)))
        handles.append(model.head.register_forward_hook(lambda m, x, y: outputs.append(y)))
        with deterministic(model, device):
            for start in range(0, 512, 128):
                batch = items(list(range(start, start+128))).to(device)
                actual = model(batch)
                require(len(outputs) == 1, "末层调用次数异常")
                out = outputs.pop()
                before = out.mean(0) if job.steps else out
                require(actual.shape == (128, 10) and torch.isfinite(actual).all().item()
                        and torch.equal(actual, before/job.recipe.output_divisor), "缩放位置错误")
                raw.extend(before.double().std(1, correction=0).tolist())
                effective.extend(actual.double().std(1, correction=0).tolist())
    finally:
        for handle in handles:
            handle.remove()
    stats = {}
    for name, (n, zero, top) in zip(NAMES, counters, strict=True):
        require(n > 0 and 0 <= zero+top <= n, "激活计数错误")
        stats[name] = dict(total=n, zero=zero, top=None if job.kind == "a" else top)
    w, b = model.head[4].weight.double(), model.head[4].bias.double()
    l1 = w.abs().sum(1)
    private = dict(row_l1=l1.tolist(), bias=b.tolist())
    high = None if job.kind == "a" else float((l1+b.abs()).max()/job.recipe.output_divisor)
    return dict(n=len(raw), raw_sd=sum(raw)/512, effective_sd=sum(effective)/512,
                norm=float(w.norm()), upper=high, layers=stats), private


def run(root, reg, card, device):
    seal = lf(root/"seal.json")
    items = checked(root/"data/T.pt", reg["data"]["splits"]["T"])
    for job in for_card(jobs(), card):
        require(guard.check_card()["card"] == card, "设备改变")
        start = time.time_ns()
        row, model, state = restore(root, job, reg, device, card, builder=build)
        public, private = measure(job, model, items, device)
        check_state(model, state)
        guard.write_record(root/"probe"/(job.key+".json"),
                           dict(key=job.key, seal=seal, weights=row["weights_sha256"], card=card,
                                start_ns=start, end_ns=time.time_ns(), result=public, private=private))
        del model, state


def finish(root, commit):
    seal = read(root/"seal.json")
    require(seal["commit"] == commit and not (root/"diagnostic_failed").exists(), "诊断来源不符")
    fingerprint = lf(root/"seal.json")
    directory(root, "probe", jobs())
    last = [seal["done_ns"]]*2
    report = {}
    for job in jobs():
        path = root/"probe"/(job.key+".json")
        record = read(path)
        result = record["result"]
        card = (job.seed-1) % 2
        row = read(root/"training"/(job.key+".json"))
        require(record["weights"] == row["weights_sha256"] and record["key"] == job.key
                and record["seal"] == fingerprint and record["card"] == card
                and last[card] < record["start_ns"] < record["end_ns"]
                and result["n"] == 512 and tuple(result["layers"]) == NAMES
                and math.isclose(result["raw_sd"]/job.recipe.output_divisor, result["effective_sd"],
                                 rel_tol=1e-5, abs_tol=1e-8), "诊断来源或缩放不符")
        last[card] = record["end_ns"]
        report[job.key] = dict(result=result, record_hash=lf(path))
    return dict(commit=commit, seal=fingerprint, models=report, done_ns=max(last))
