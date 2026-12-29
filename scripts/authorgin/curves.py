"""A 的全量十折曲线。开封前的父任务只能得到进度和摘要。"""
import hashlib
import os
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

from countgin.base import check, digest, fingerprint, load_json, need, read_pack, record, stamp
from countgin.runtime import compare
from countgin.schedule import check_gpu, schedule
from . import exact, legacy
from .gate import DATA, GRID, admit, configure, environment, git, official, root

EPOCHS = 350
STEPS = 50


def name(key, fold, cell):
    return f"{key}-f{fold}-c{cell}"


def assignments():
    # 同一组的四个格子同时起跑，每个进程均衡承担大小两档批量。
    return {f"g{gpu}w{lane}": [(k, f, (lane-f//2) % 4)
                               for k in ("rb", "r5") for f in range(gpu, 10, 2)]
            for gpu in (0, 1) for lane in range(4)}


def params(model):
    h = hashlib.sha256()
    for key, v in model.state_dict().items():
        buf = v.detach().cpu().numpy()
        h.update(key.encode("utf8"))
        h.update(fingerprint(buf).encode("ascii"))
    return h.hexdigest()


def files():
    ver, approval = admit("curves")
    home = root()
    intake = load_json(home/"reports/intake.json", approval["intake"])
    need(intake["commit"] == approval["preparation"], "数据来源")
    git("merge-base", "--is-ancestor", intake["commit"], ver)
    need(not git("diff", "--name-only", intake["commit"], ver, "--",
                 *("scripts/authorgin/"+m+".py" for m in
                   ["intake", "gate", "legacy", "exact", "parity", "verify"])),
         "已验收源码变化")
    need((home/"source/upstream/dataset.zip").stat().st_mode & 0o777 == 0, "归档权限")
    return ver, intake, home/"author", home/"curves"


def one(cls, ds, config, arrays, place, run, version):
    key, fold, cell = config
    ident = name(*config)
    start = time.perf_counter()
    begun = stamp()
    train = np.flatnonzero(arrays["fold"] != fold)
    valid = np.flatnonzero(arrays["fold"] == fold)
    _, N, C = DATA[key]
    need(len(train)+len(valid) == N and len(train) >= 128 and len(valid) > 0, "折号")
    size, drop = GRID[cell]
    legacy.init_random(0)
    model = exact.create(cls, C, drop, ds.device)
    init_hash = params(model)
    opt = legacy.LegacyAdam(model)
    batches = ds.evaluation(valid)
    correct = []
    draw_hash = hashlib.sha256()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, EPOCHS+1):
        need(not (run/"STOP").exists(), "批次中止")
        lr = legacy.rate(epoch)
        model.train()
        losses = []
        for _ in range(STEPS):
            ids = legacy.batch_order(train, size)
            draw_hash.update(ids.tobytes())
            batch = ds.batch(ids)
            model.zero_grad(set_to_none=True)
            pred = exact.forward(model, batch)
            loss = F.cross_entropy(pred, batch[3])
            losses.append(loss.detach())
            loss.backward()
            need(model.eps.grad is None, "应为 GIN-0")
            opt.step(lr)
        hits, ce, finite = exact.evaluate(model, batches)
        ok = finite & ce.isfinite() & torch.isfinite(torch.stack(losses)).all()
        need(bool(ok), "非有限训练或验证")
        hits = int(hits)
        need(0 <= hits <= len(valid) and opt.steps == epoch*STEPS, "曲线完整性")
        correct.append(hits)
        if epoch % 25 == 0:
            print("progress", ident, epoch, round(time.perf_counter()-start, 1), flush=True)
    need(all(bool(torch.isfinite(t).all()) for t in model.state_dict().values())
         and not bool(model.eps.any()), "模型终态")
    final = run/"weights"/(ident+".pt")
    with final.open("xb") as f:
        torch.save(dict(state=model.state_dict(), config=config, commit=version, seed=0,
                        last_epoch=EPOCHS), f)
    weight_sha = digest(final)
    final.chmod(0)
    curve = run/"private"/(ident+".json")
    summary = dict(id=ident, key=key, fold=fold, cell=cell, batch=size, dropout=drop,
                   seed=0, epochs=EPOCHS, steps=opt.steps, train_n=len(train), n=len(valid),
                   order=fingerprint(train, valid), initial=init_hash, weights=weight_sha,
                   selection=draw_hash.hexdigest(), commit=version, gpu=place,
                   peak_bytes=torch.cuda.max_memory_allocated(), started=begun,
                   elapsed=time.perf_counter()-start, closed=stamp())
    curve_sha = record(curve, dict(summary, correct=correct))
    curve.chmod(0)
    record(run/"public"/(ident+".json"), dict(summary, curve=curve_sha))
    print("complete", ident, round(time.perf_counter()-start, 1), flush=True)


def worker(run, unit):
    ver, intake, source, place = files()
    need(str(place) == run and unit in assignments(), "任务范围")
    record(place/(unit+".claim"), dict(commit=ver, claimed=stamp()))
    info = load_json(place/"started.json")
    device_id = int(unit[1])
    need(info["commit"] == ver and os.environ.get("CUDA_VISIBLE_DEVICES") == str(device_id),
         "进程来源")
    compare(info["environment"], environment())
    device = configure()
    cls, _ = official()
    current = None
    for config in assignments()[unit]:
        key = config[0]
        if key != current:
            data = read_pack(source/(key+".npz"), intake["datasets"][key]["archive"])
            ds = exact.Raw(data, device)
            current = key
        one(cls, ds, config, data, device_id, place, ver)


def receipts(run, ver, intake):
    expected = {name(k, f, c) for k in DATA for f in range(10) for c in range(4)}
    for sub, suffix in [("public", ".json"), ("private", ".json"), ("weights", ".pt")]:
        need({p.name for p in (run/sub).iterdir()} == {x+suffix for x in expected}, "文件清单")
    previous, init, orders = {}, {}, {}
    for ident in sorted(expected):
        doc = load_json(run/"public"/(ident+".json"))
        key, fold, cell = doc["key"], doc["fold"], doc["cell"]
        need(ident == doc["id"] == name(key, fold, cell) and doc["commit"] == ver
             and doc["steps"] == STEPS*EPOCHS and doc["epochs"] == EPOCHS
             and doc["seed"] == 0 and (doc["batch"], doc["dropout"]) == GRID[cell]
             and doc["n"] == intake["datasets"][key]["fold_n"][fold]
             and doc["train_n"]+doc["n"] == DATA[key][1], "配置回执")
        for sub, suffix in [("private", ".json"), ("weights", ".pt")]:
            path = run/sub/(ident+suffix)
            need(path.is_file() and not path.is_symlink() and path.stat().st_nlink == 1
                 and path.stat().st_mode & 0o777 == 0, "封存权限")
        need(init.setdefault(key, doc["initial"]) == doc["initial"], "配对初值不符")
        pos = key, fold, doc["batch"]
        need(orders.setdefault(pos, doc["selection"]) == doc["selection"], "同批量抽样不符")
        previous[ident] = doc
    need(len(previous) == 80, "拟合次数")
    return previous


def main():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "调度者不可见显卡")
    need(os.environ.get("MKL_CBWR") == "COMPATIBLE", "数学库设置")
    ver, intake, source, run = files()
    units = assignments()
    plan = [name(*c) for items in units.values() for c in items]
    need(len(plan) == len(set(plan)) == 80 and
         all(int(u[1]) == f % 2 for u, group in units.items() for _, f, _ in group), "调度")
    for key in DATA:
        check(source/(key+".npz"), intake["datasets"][key]["archive"])
    env = environment(True)
    need(env == intake["environment"], "软件环境变化")
    devices = check_gpu()
    run.mkdir(mode=0o700)
    for sub in ["public", "private", "weights"]:
        (run/sub).mkdir()
    info = dict(commit=ver, environment=env, devices=devices, started=stamp(), plan=units)
    initial = record(run/"started.json", info)
    jobs = {u: (None, None, None, int(u[1])) for u in units}
    schedule("A", run, "authorgin.curves", run, jobs)
    check(run/"started.json", initial)
    previous = receipts(run, ver, intake)
    for key in DATA:
        check(source/(key+".npz"), intake["datasets"][key]["archive"]).chmod(0)
    print(record(root()/"reports"/"curves.json",
                 dict(**info, started_sha=initial, completed=stamp(), receipts=previous)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(*sys.argv[1:])
