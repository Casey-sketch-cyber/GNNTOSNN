"""04o 冻结特征与训练集内探针。不读 W，不改变任何主体。"""
import os
import time

import numpy as np
from torch import nn
import torch

import direct_guard as guard
from direct_export import read
from gin_dose_train import check_state, deterministic, restore
from gin_inputs import digest
from gin_learn import parameters
from gin_noise import require
from gin_study import content_hash
from gnn2snn.direct_train.network import Steps
from gnn2snn.teachers.state import seed_all, sha256
from if_scale_model import Run as Old, SEEDS as OLD_SEEDS, build as previous_model
from readout_data import OLD_REG, OLD_SHA, indices, sealed
from readout_features import extract
from readout_model import build
from readout_ridge import (LINEAR, NEIGHBOR, centered, design, fingerprint, fit, hits, logits)

HISTORIC = "f855f4a09aff4f31af8a5638ef34234ba147c8ab8b982fb369ad168d068ab057"
TRAIN = "f250c15558576403ff38bd65045ad6cd19e4870e"
INNER = 47028
EPOCHS = 40


def historic():
    return [Old("gcn-"+arm, i) for arm in ("A", "P", "C") for i in OLD_SEEDS]


def family(job):
    if job in historic():
        return "old"
    if job.tag == "IL":
        return "center"
    if job.tag == "IO":
        return "sync"
    return "plain"


def tasks(confirmed):
    # 保持确认模型实际顺序，只取要在 R 上拟合的主体。每种配置每批八号。
    return historic()+[j for j in confirmed if family(j) != "plain"]


def save_arrays(path, arrays):
    require(all(v.dtype.kind in "fiu" and np.isfinite(v).all() for v in arrays.values()),
            "非数值或非有限缓存")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as f:
        np.savez(f, **arrays)
        f.flush()
        os.fsync(f.fileno())
    path.chmod(0o400)
    guard.sync_dir(path.parent)
    return sha256(path)


def load_arrays(path, expected):
    require(path.resolve(strict=True) == path and path.stat().st_mode & 0o777 == 0o400
            and sha256(path) == expected, "系数或缓存散列不符")
    with np.load(path, allow_pickle=False) as reader:
        return {k: reader[k] for k in reader.files}


def info(root, job, confirm_reg):
    if family(job) != "old":
        require(confirm_reg["commit"] == TRAIN and job.key in confirm_reg["jobs"], "确认源不符")
        return root, confirm_reg, build
    old = guard.personal_dir()/"gnntosnn-04n/fit"
    require(sha256(old/"registration.json") == OLD_SHA and sha256(old/"frozen.json") == HISTORIC
            and sha256(OLD_REG) == OLD_SHA, "历史封存变化")
    rec = read(old/"frozen.json")
    key = "training/"+job.key+".json"
    require(sha256(old/key) == rec["files"][key] == sha256(OLD_REG.parent/key),
            "历史训练记录与封存不同")
    return old, read(OLD_REG), previous_model


def refit(job, r, v, device, continuous, check, epochs=EPOCHS):
    """重建同编号初始头。用原池化时序拟合 IF，先平均再拟合 ReLU。"""
    require(job in historic() and (job.steps or not continuous), "旧头类型错误")
    seed_all(job.seed)
    head = previous_model(job, job.config()).head
    if continuous:
        head[1], head[3] = nn.ReLU(), nn.ReLU()
    nodes = [m.node for m in head.modules() if isinstance(m, Steps)]
    count, start = parameters(head)
    head.to(device)
    opt = torch.optim.Adam(head.parameters(), lr=.004)
    stream = torch.Generator().manual_seed(job.seed)

    def tensors(cache):
        pooled = torch.as_tensor(cache["pooled"], device=device)
        if not nodes:
            pooled = pooled.mean(dim=1)
        return pooled, torch.as_tensor(cache["label"], device=device)

    x, y = tensors(r)
    p, q = tensors(v)

    def forward(x):
        if not nodes:
            return head(x)
        for node in nodes:
            node.reset()
        return head(x.transpose(0, 1).contiguous()).mean(0)

    @torch.no_grad()
    def evaluate(x, y):
        with deterministic(head, device):
            scores = torch.cat([forward(t) for t in x.split(128)])
            require(torch.isfinite(scores).all().item(), "重拟合预测非有限")
            return int((scores.argmax(1) == y).sum().item())

    trace = []
    for epoch in range(1, epochs+1):
        head.train()
        ids = torch.randperm(len(y), generator=stream).to(device)
        total = torch.zeros((), dtype=torch.float64, device=device)
        for ii in ids.split(128):
            opt.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(forward(x[ii]), y[ii])
            loss.backward()
            opt.step()
            total += len(ii)*loss.detach()
        require(torch.isfinite(total).item(), "重拟合训练非有限")
        trace.append(float(total.item()/len(y)))
        if epoch % 20 == 0:
            check()
    record = dict(train=evaluate(x, y), val=evaluate(p, q), parameters=count, initial=start,
                  trained=parameters(head)[1], loss=trace, epochs=epochs, lr=.004, batch=128,
                  seed=job.seed, shuffle=digest(stream.get_state()))
    return record, {k: t.detach().cpu().numpy() for k, t in head.state_dict().items()}


def correct(cache):
    return int((cache["logits"].argmax(axis=1) == cache["label"]).sum())


def center_record(cache, mean, matrix):
    _, record = centered(cache["logits"].astype(np.float64), cache["m0"], mean, matrix, cache["label"])
    return record


def pack(dest, prefix, state):
    for key, value in state.items():
        dest[prefix+"."+key] = value


def unpack(dest, prefix):
    return {k[len(prefix)+1:]: v for k, v in dest.items() if k.startswith(prefix+".")}


def ridge_models(job, r, v, arrays):
    learn, select = indices(torch.from_numpy(r["label"]), 300, INNER)
    require((len(learn), len(select)) == (27000, 3000), "岭内部分割变化")
    result = dict(inner=dict(seed=INNER, learn=digest(learn), select=digest(select)), ridge={})
    for k in LINEAR+(NEIGHBOR if family(job) == "sync" else ()):
        x = design(r, k)
        model, report = fit(x, r["label"], learn.numpy(), select.numpy())
        report["train"] = int(hits(model, x, r["label"]).sum())
        del x
        z = logits(model, design(v, k))
        report["val"] = int((z.argmax(axis=1) == v["label"]).sum())
        result["ridge"][k] = report
        pack(arrays, k, model)
        if k == "sum" and family(job) == "old":
            arrays["m0mean"] = r["means"][:, 0].mean(0)
            _, result["fixed_v"] = centered(z, v["means"][:, 0], arrays["m0mean"],
                                             model["scale"][:, None]*model["weights"], v["label"])
    return result


def activity(cache):
    counts = cache["counts"].sum(axis=0, dtype=np.int64)
    require(np.all(counts[:, 1:] >= 0) and np.all(counts[:, 0] >= counts[:, 1])
            and np.all(counts[:, 1:2] >= counts[:, 2:]), "活动边计数错误")
    return dict(edge_counts=counts.tolist(),
                rms=np.sqrt((cache["edge"][:, :, 7:10]**2).mean(axis=(0, 3))).tolist())


def prepare_job(root, output, job, confirm_reg, card, device, data, routine, check, commit):
    start = time.time_ns()
    sealed(root)
    mode = family(job)
    require(mode in ("old", "sync", "center") and card == (job.seed-1) % 2, "探针身份不符")
    base, reg, builder = info(root, job, confirm_reg)
    row, model, state = restore(base, job, reg, device, card, builder=builder)
    record = dict(key=job.key, kind=mode, seed=job.seed, card=card, commit=commit,
                  start_ns=start, training=content_hash(row), weights=row["weights_sha256"],
                  train_commit=reg["commit"], best=row["selected_epoch"])
    guard.write_record(output/"opened"/(job.key+".json"), record)
    check()
    lib = routine if mode == "sync" else None
    r = extract(model, data[0], device, job.seed, "R", mode, lib, 4)
    check()
    v = extract(model, data[1], device, job.seed, "V", mode, lib, 4)
    check_state(model, state)
    require(not model.training, "冻结主体发生状态变化")
    record.update(train=correct(r), val=correct(v))
    if mode != "old":
        reload = read(root/"reload"/(job.key+".json"))
        require((record["train"], record["val"]) == (reload["train"], reload["val"]),
                "冻结探针改变原模型输出")
    else:
        require(record["val"] == read(base/"reload"/(job.key+".json"))["val"], "旧主体 V 不符")
    arrays = {}
    if mode == "center":
        arrays.update(m0mean=r["m0"].mean(0), matrix=model.head.weight.detach().cpu().numpy().T.copy())
        record["fixed_v"] = center_record(v, arrays["m0mean"], arrays["matrix"])
    else:
        if mode == "old":
            require(np.allclose(r["pooled"].mean(axis=1), design(r, "sum"), rtol=2.e-5, atol=2.e-4),
                    "池化与残差展开不一致")
            record["refit"] = {}
            for label in (("original", "continuous") if job.steps else ("original",)):
                res, weights = refit(job, r, v, device, label == "continuous", check)
                record["refit"][label] = res
                pack(arrays, label, weights)
        else:
            record.update(direct_error=float(r["checked_error"]), checks=int(r["checks"]),
                          activity_r=activity(r),
                          activity_v=activity(v))
        record.update(ridge_models(job, r, v, arrays))
    check_state(model, state)
    sealed(root)
    path = output/"parameters"/(job.key+".npz")
    checksum = save_arrays(path, arrays)
    saved = load_arrays(path, checksum)
    require(fingerprint(saved) == fingerprint(arrays), "持久化参数变化")
    check()
    record.update(parameters_sha256=checksum, arrays=fingerprint(arrays), done_ns=time.time_ns())
    guard.write_record(output/"reports"/(job.key+".json"), record)
    print("probe complete", job.key, flush=True)
