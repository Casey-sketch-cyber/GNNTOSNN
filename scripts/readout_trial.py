"""04o 探针的合成负载预演。无真实图、训练权重和 W 接口。"""
from pathlib import Path
import time

import numpy as np
import torch

import direct_guard as guard
from batch_packed import synthetic
from direct_export import read
from gin_dose_budget import configure
from gin_dose_data import subset
from gin_dose_train import predict
from gin_noise import require
from gin_train_barrier import together
from gin_inputs import packed
from gnn2snn.teachers.state import seed_all
from if_scale_guard import check_device
from if_scale_model import Run as Old, build as previous_model
from readout_data import indices
from readout_edges import library
from readout_features import extract
from readout_model import Run, build
from readout_probe import INNER, refit, ridge_models, unpack
from readout_ridge import GRID, LINEAR, NEIGHBOR, design, fingerprint, fit, hits

NEW_CASES = (("IO", 0, 0, "sync"), ("IL", 20, 1, "center"),
             ("RO", 20, 3, "plain"), ("ZO", 20, 1, "plain"))


def memory():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1])*1024
    raise ValueError("无法检查主机内存")


def ridge_trial(seed, exercise=None):
    t0 = time.monotonic()
    y = torch.arange(30000) % 10
    learn, select = indices(y, 300, INNER)
    rng = np.random.Generator(np.random.PCG64(seed))
    cache = dict(means=rng.standard_normal((30000, 5, 146)),
                 edge=rng.standard_normal((30000, 4, 11, 146)), label=y.numpy())
    require((len(learn), len(select)) == (27000, 3000), "规模不符")
    tested = []
    t1 = time.monotonic()
    if exercise != "sync":
        x = design(cache, "T")
        require(x.shape == (30000, 4234), "特征规模不符")
        model, stats = fit(x, y.numpy(), learn.numpy(), select.numpy())
        stats["train"] = int(hits(model, x, y.numpy()).sum())
        del x, model
    if exercise is not None:
        # 两张卡各有一路同时演练正式提取后的全部组装、选参和预测逻辑。
        job = Run("IO", 0, 0, 1111) if exercise == "sync" else Old("gcn-A", 1012)
        val = dict(means=rng.standard_normal((5000, 5, 146)),
                   edge=rng.standard_normal((5000, 4, 11, 146)), label=np.arange(5000) % 10)
        arrays = {}
        reports = ridge_models(job, cache, val, arrays)
        for key, report in reports["ridge"].items():
            model = unpack(arrays, key)
            require(fingerprint(model) == report["fingerprint"]
                    and hits(model, design(val, key), val["label"]).sum() == report["val"],
                    "合成岭打包或预测不符")
            tested.append(key)
        if exercise == "sync":
            stats = reports["ridge"]["T"]
        else:
            require(reports["fixed_v"]["before"] == reports["ridge"]["sum"]["val"]
                    and arrays["m0mean"].shape == (146,), "合成直达项核对失败")
    end = time.monotonic()
    return dict(shape=[30000, 4234], seconds=end-t0, solve=end-t1, tested=tested, **stats)


def synthetic_forward(seed, device, lib):
    train = subset(packed(synthetic(131, 47070+seed)), torch.arange(2, 131))
    val = subset(packed(synthetic(21, 48070+seed)), torch.arange(2, 21))
    results = []
    for tag, p, w, mode in NEW_CASES:
        job = Run(tag, p, w, seed)
        seed_all(job.seed)
        model = build(job, job.config()).to(device).eval()
        clean = predict(model, train, device)
        out = extract(model, train, device, job.seed, "R", mode, lib if mode == "sync" else None, 4)
        require(np.array_equal(clean, out["logits"].argmax(1) == out["label"]), "合成计数改变")
        results.append(dict(job=job.key, count=len(clean), checks=int(out.get("checks", 0)),
                            error=float(out.get("checked_error", 0.))))
    heads = []
    for arm in ("A", "P", "C"):
        job = Old("gcn-"+arm, seed-100)
        seed_all(job.seed)
        model = previous_model(job, job.config()).to(device).eval()
        r = extract(model, train, device, job.seed, "R", "old")
        v = extract(model, val, device, job.seed, "V", "old")
        require(np.allclose(r["pooled"].mean(1), design(r, "sum"), rtol=2.e-5, atol=2.e-4)
                and np.array_equal(predict(model, val, device), v["logits"].argmax(1) == v["label"]),
                "合成旧主体不一致")
        rows = []
        for continuous in ((False, True) if job.steps else (False,)):
            stamp, _ = refit(job, r, v, device, continuous, lambda: None, epochs=2)
            rows.append(stamp)
        require(len({(s["initial"], s["shuffle"], s["parameters"]) for s in rows}) == 1
                and all(s["initial"] != s["trained"] for s in rows), "预演重置、训练或打乱不符")
        heads.append(dict(job=job.key, summaries=rows))
    return results, heads


def trial_lane(index, card, work, gate):
    import resource
    with together(gate):
        check_device(card)
        device = configure(card, index)
        lib = library(work/"edges.so")
        seed = 1111+card+2*index
        gate.wait()
        start = time.time_ns()
        rows, heads = synthetic_forward(seed, device, lib)
        torch.cuda.synchronize(device)
        peak = torch.cuda.max_memory_allocated(device)
        gate.wait()
        ridge = ridge_trial(49000+seed, ("sync", "old")[card] if index == 0 else None)
        report = dict(index=index, card=card, seed=seed, rows=rows, heads=heads, ridge=ridge,
                      peak=peak, rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,
                      available=memory(), start_ns=start, done_ns=time.time_ns())
        guard.write_record(work/"synthetic"/f"lane{card}-{index}.json", report)


def tested(work, card, commit):
    return dict(commit=commit, card=card, lanes=[
        read(work/"synthetic"/f"lane{card}-{index}.json") for index in range(4)])


def validate_tests(tests, commit, available):
    require(len(tests) == 2, "预演卡数错误")
    rss = 0
    for card, test in enumerate(tests):
        require(test["card"] == card and test["commit"] == commit and len(test["lanes"]) == 4
                and sum(v["peak"] for v in test["lanes"]) < 64*2**30, "预演卡、并发或显存有误")
        for i, v in enumerate(test["lanes"]):
            seed = 1111+card+2*i
            r = v["ridge"]
            require((v["index"], v["card"], v["seed"]) == (i, card, seed)
                    and v["done_ns"] > v["start_ns"] and min(v["peak"], v["rss"], v["available"]) > 0
                    and r["shape"] == [30000, 4234] and 0 < r["solve"] <= r["seconds"]
                    and len(r["correct"]) == len(GRID) and r["selected"] in GRID
                    and r["used"] == r["features"] == 4234 and 0 <= r["train"] <= 30000,
                    "四路拟合预演未通过")
            expected = (LINEAR+(NEIGHBOR if card == 0 else ())) if i == 0 else ()
            require(r["tested"] == list(expected), "合成探针覆盖不全")
            rss += v["rss"]
            require(len(v["rows"]) == 4 and len(v["heads"]) == 3, "预演结构不全")
            for row, (tag, p, w, mode) in zip(v["rows"], NEW_CASES, strict=True):
                require(row["job"] == Run(tag, p, w, seed).key and row["count"] == 129
                        and row["checks"] == (3 if mode == "sync" else 0)
                        and 0 <= row["error"] <= 1.e-11, "合成前向未通过")
            for arm, a in zip(("A", "P", "C"), v["heads"], strict=True):
                require(a["job"] == Old("gcn-"+arm, seed-100).key
                        and len(a["summaries"]) == (2 if arm == "A" else 1)
                        and all(k["epochs"] == 2 and k["seed"] == seed-100 and 0 <= k["train"] <= 129
                                and 0 <= k["val"] <= 19 for k in a["summaries"]), "合成旧头未通过")
    require(rss < available, "主机峰值之和超过预演前可用内存")
    return rss
