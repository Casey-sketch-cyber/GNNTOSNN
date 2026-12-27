"""B 的 CUDA 合成压力验收。四个独立单卡进程同时使用每张空闲卡。"""
import os
import sys
import time

import numpy as np
import torch

from countgin.base import check, load_json, need, record, stamp
from countgin.runtime import compare
from countgin.schedule import check_gpu, schedule
from . import audit, check_ops, fitting, legacy, models, recipes
from .gate import bound, configure, environment, official, root

LONG = (("gt", 0), ("pna", 0), ("gin", 2), ("gin", 3), ("gated", 0),
        ("gat", 0), ("sage", 0), ("gcn", 0), ("gin", 0), ("gin", 1))
SEED = 5402


def plan():
    short = [(m, i) for i in range(1, 8) for m in recipes.NETS if (m, i) not in LONG]
    return {f"lane{i}": (short[i::8], LONG[i::8], i, i % 2) for i in range(8)}


def sample(count, seed):
    """普通树加弦，另含一个 3782 点、4783 边、最大度数 3062 的图。"""
    rng = np.random.default_rng(seed)
    sizes = rng.integers(290, 690, size=count, dtype=np.int32)
    sizes[0] = 3782
    coords, edges = [], []
    offset = 0
    for j, n in enumerate(sizes):
        end = np.arange(1, n, dtype=np.int32)
        if j == 0:
            begin = np.where(end <= 3062, 0, end-1).astype(np.int32)
            left = np.arange(1, 1003, dtype=np.int32)
            first, second = np.r_[begin, left], np.r_[end, left+1]
        else:
            begin = rng.integers(0, end, dtype=np.int32)
            extra = np.flatnonzero(begin[1:] != end[1:]-2).astype(np.int32)+2
            extra = extra[:int(n//5)]
            first, second = np.r_[begin, extra-2], np.r_[end, extra]
        pair = np.stack([first, second])
        need((first < second).all() and len(np.unique(first*n+second)) == len(first),
             "合成边")
        coords.append(np.concatenate([pair, pair[::-1]], axis=1))
        edges.append(pair+offset)
        offset += int(n)
    p = legacy.packed_arrays(sizes, coords, rng.permutation(np.arange(count) % 5))
    p["edge"] = np.concatenate(edges, axis=1)
    p["ptr"] = np.r_[0, p["n"].cumsum()].astype(np.int32)
    p["eptr"] = np.r_[0, (p["m"]//2).cumsum()].astype(np.int32)
    need(p["m"].max() == 9566 and np.bincount(p["edge"].ravel()).max() == 3062,
         "合成规模")
    return p


def modern(cls, source, cfg, stop):
    train, validation, _, avg = source
    torch.cuda.reset_peak_memory_stats()
    legacy.init_random(SEED)
    net = models.build(cls, "r5", cfg, 5, avg, train.device)
    opt = fitting.Optimizer(net, cfg)
    ids = np.arange(train.count)
    torch.cuda.synchronize()
    start = time.monotonic()
    for e in range(1, 5):
        need(not stop.exists(), "停止")
        opt.begin(e, 1)
        losses = []
        for step in range(cfg.updates):
            order = ids[:cfg.batch] if step == 0 else legacy.batch_order(ids, cfg.batch)
            losses.append(opt.update(train.batch(order)))
        need(bool(torch.isfinite(torch.stack(losses)).all() & opt.finite()), "更新非有限")
        scores = fitting.infer(net, cfg, validation)
        need(tuple(scores.shape) == (64, 5), "验证")
    torch.cuda.synchronize()
    need(opt.steps == 128, "没有覆盖四轮")
    return dict(method=cfg.model, cell=cfg.cell, steps=opt.steps, epochs=4,
                seconds=time.monotonic()-start, allocated=torch.cuda.max_memory_allocated(),
                full=False, reloaded=False)


def worker(location, unit):
    sha = bound()
    work = root()/("gpu-"+sha[:10])
    need(location == str(work) and unit in plan(), "压力验收范围")
    prior = load_json(work/"started.json")
    need(prior["commit"] == sha and prior["synthetic"] is True, "压力验收版本")
    compare(prior["environment"], environment())
    short, long, lane, gpu = plan()[unit]
    need(os.environ["CUDA_VISIBLE_DEVICES"] == str(gpu), "卡号")
    device = configure()
    cls, _ = official()
    dest = work/unit
    dest.mkdir()
    check_ops.extremes(device)
    params = check_ops.test_recipes(cls, device, 2 if gpu == 0 else 5) if lane < 2 else None
    training, valid = sample(256, SEED), sample(64, SEED+1)
    data = fitting.sources(training, valid, "gin", device)
    stop = work/"STOP"
    checked = []
    for name, i in list(short)+list(long):
        cfg = recipes.recipe(name, i)
        if cfg.step:
            row, trace = fitting.trial(cls, "r5", cfg, SEED, data[cfg.author], dest, sha, stop)
            audit.trajectory(dict(row, history=trace), 64, True)
            report = {k: row[k] for k in ("method", "cell", "steps", "epochs", "seconds", "allocated")}
            report.update(full=True, reloaded=True)
        else:
            report = modern(cls, data[False], cfg, stop)
        report["reserved"] = torch.cuda.max_memory_reserved()
        checked.append(report)
        print("completed", name, i, report["steps"], round(report["seconds"], 2), flush=True)
    result = dict(gpu=gpu, unit=unit, tests=checked, params=params, extremes=True)
    print("sealed", unit, record(work/(unit+".json"), result), flush=True)


def main():
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "父进程不使用显卡")
    sha, env = bound(), environment(True)
    devices = check_gpu()
    jobs = plan()
    work = root()/("gpu-"+sha[:10])
    work.mkdir(mode=0o700)
    mark = dict(commit=sha, synthetic=True, environment=env, devices=devices,
                seed=SEED, started=stamp())
    header = record(work/"started.json", mark)
    schedule("cuda", work, "authorgin.check_cuda", work, jobs)
    check(work/"started.json", header)
    tests = []
    peaks, reserved = [0, 0], [0, 0]
    for u, (small, large, index, gpu) in jobs.items():
        last = (work/(u+".log")).read_text().strip().splitlines()[-1].split()
        need(last[:2] == ["sealed", u], "进程回执")
        info = load_json(work/(u+".json"), last[2])
        need(info["gpu"] == gpu and u == info["unit"] and info["extremes"], "进程或梯度校验")
        need([(r["method"], r["cell"]) for r in info["tests"]] == list(small)+list(large),
             "配置清单")
        peaks[gpu] += max(r["allocated"] for r in info["tests"])
        reserved[gpu] += max(r["reserved"] for r in info["tests"])
        tests.extend(info["tests"])
        if index < 2:
            need(set(info["params"]) == set(recipes.NETS), "小图单测")
    need(len(tests) == 56 and {(x["method"], x["cell"]) for x in tests} ==
         {(m, i) for m in recipes.NETS for i in range(8)}, "覆盖")
    need(sum(x["full"] and x["reloaded"] for x in tests) == 10, "高学习率覆盖")
    need(max(peaks) <= max(reserved) < 64*2**30, "四进程保守峰值过大")
    obj = dict(**mark, completed=stamp(), activity=tests, summed_allocated=peaks,
               summed_reserved=reserved,
               extrema=True, small_all=[2, 5], synthetic_max=[3782, 4783, 3062])
    print(record(root()/"reports"/("gpu-test-"+sha[:10]+".json"), obj))


if __name__ == "__main__":
    need(root().parent.name == "rank" and os.environ["MKL_CBWR"] == "COMPATIBLE", "B")
    if len(sys.argv) == 1:
        main()
    else:
        worker(*sys.argv[1:])
