"""04i 服务器入口。仅使用最前 512 张训练图、原权重和无标签前向。"""
import hashlib
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch_geometric.data import Batch

import collect_gin_noise as noise
import direct_guard as guard
from collect_gin_noise import (ReproductionError, TRAIN_E, failed_numbers, files, fingerprint,
                               input_file, old_model, old_registry)
from gin_mech_probe import WINDOW, Activities
from gin_noise import require
from gin_noise_sources import NODES
from gin_spatial import Observer
from gin_spatial_sources import LOCK, ORDER16, evidence, matrix
from gnn2snn.teachers.state import revision, sha256, versions

BRANCH = "refs/remotes/origin/codex/gin-spatial"
OUT = "gnntosnn-04i-spatial"
LIMIT = 7200


def source():
    guard.check_sources()
    for name, mod in tuple(sys.modules.items()):
        if name.startswith(("gin_", "collect_gin_")):
            require(Path(mod.__file__).resolve().parent == Path.cwd() / "scripts", "实现来源错误")
    commit = revision()
    require(subprocess.check_output(["git", "rev-parse", BRANCH], text=True).strip() == commit,
            "运行副本与远端不一致")
    subprocess.run(["git", "merge-base", "--is-ancestor", LOCK, commit], check=True)
    subprocess.run(["git", "diff", "--quiet", LOCK, "--", "src", "configs", "tasks",
                    "results", "scripts", ":(exclude)scripts/*gin_spatial*.py"], check=True)
    return commit


def batches_by_size(data):
    batches, order = noise.train_batches(data)
    require(order == ORDER16, "04h 训练序列不符")
    standard, digest = [], hashlib.sha256()
    for i in range(0, len(batches), 8):
        batch = Batch.from_data_list([g for small in batches[i:i+8] for g in small.to_data_list()])
        require(batch.num_graphs == 128 and batch.y is None, "标准档分批错误")
        for part in (batch.x, batch.edge_index, batch.ptr):
            digest.update(part.contiguous().numpy().tobytes())
        standard.append(batch)
    require(len(standard) == 4 and sum(b.num_nodes for b in standard) == NODES, "图或节点数不符")
    return {16: batches, 128: standard}, {"16": order, "128": digest.hexdigest()}


def reproduce(now, old, family):
    """收齐所有偏差。失败时保留诊断所需的旧格式统计，不暴露新指标。"""
    if family == "plus":
        return noise.reproduce(now, old)
    require(family == "gin", "未知骨架")
    issues = []
    worst = dict(absolute=0., relative_to_limit=0., rate=0., tv=0.)

    def check(error, limit, key, name):
        if not (0 <= error <= limit):
            issues.append(dict(layer=key, metric=name, error=error, limit=limit))

    if now["graphs"] != old["graphs"] or old["graphs"] != WINDOW:
        issues.append(dict(metric="graphs"))
    for section, width in (("layers", 8), ("blocks", 4)):
        if now[section].keys() != old[section].keys() or len(now[section]) != width:
            issues.append(dict(metric=section))
        for key, ref in old[section].items():
            x = now[section].get(key, {})
            n = ref["n"]
            if n <= 0 or x.keys() != ref.keys() or x["n"] != n:
                issues.append(dict(layer=key, metric="shape"))
                continue
            metrics = ("mean", "rms") if section == "layers" else ("input", "output", "change")
            for metric in metrics:
                error = abs(x[metric] - ref[metric])
                limit = .001 + .002*abs(ref[metric])
                check(error, limit, key, metric)
                worst["absolute"] = max(worst["absolute"], error)
                worst["relative_to_limit"] = max(worst["relative_to_limit"], error/limit)
            if section == "blocks":
                continue
            if x["maximum"] != ref["maximum"]:
                issues.append(dict(layer=key, metric="maximum"))
            for metric in ("silent", "saturated"):
                if ref[metric] is None or x[metric] is None:
                    if x[metric] != ref[metric]:
                        issues.append(dict(layer=key, metric=metric))
                    continue
                rate = abs(x[metric] - ref[metric]) / n
                check(rate, .002, key, metric)
                worst["rate"] = max(rate, worst["rate"])
            h, target = x["histogram"], ref["histogram"]
            if target is None and h is None:
                continue
            if (target is None or h is None or len(h) != 9 or min(h) < 0 or sum(h) != n
                    or h[0] != x["silent"] or h[-1] != x["saturated"]):
                issues.append(dict(layer=key, metric="histogram"))
                continue
            tv = sum(abs(a-b) for a, b in zip(h, target, strict=True))/(2*n)
            check(tv, .002, key, "tv")
            worst["tv"] = max(tv, worst["tv"])
    if issues:
        raise ReproductionError(issues)
    return worst


@torch.no_grad()
def measure(model, case, batches, state):
    require(not any(m.training for m in model.modules()), "评估模式未启用")
    trace = Observer(model, case)
    acts = Activities(model, case.variant)
    rng = torch.get_rng_state().clone()
    try:
        for batch in batches:
            trace.begin(batch)
            require(torch.isfinite(model(batch)).all(), "评估输出出现非有限值")
            trace.end()
        observed = acts.finish()
    finally:
        trace.close()
        for handle in acts.handles:
            handle.remove()
    require(torch.equal(torch.get_rng_state(), rng), "评估消耗随机数")
    current = model.state_dict()
    require(current.keys() == state.keys() and all(torch.equal(v, state[k]) for k, v in current.items()),
            "权重或 BN 状态变化")
    return observed, trace.export()

def main():
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (LIMIT, LIMIT))
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.umask(0o077)
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and torch.get_num_interop_threads() == 1
            and os.environ.get("OPENBLAS_NUM_THREADS") == "1"
            and not torch.cuda.is_initialized(), "只准 CPU 单线程")
    guard.thread_counts()
    commit, base = source(), guard.personal_dir()
    start = time.time_ns()
    meta = evidence()
    require(versions() == meta["versions"] and shutil.disk_usage(base).free > 2**30,
            "版本或可用空间不符")
    data = input_file(base, meta)
    old_registry(base, TRAIN_E, create=False)
    for case in matrix():
        files(base, case, meta["sources"][case.key])
    out = base / OUT
    out.mkdir(mode=0o700, exist_ok=False)
    batches, orders = batches_by_size(data)
    reg = dict(commit=commit, start_ns=start, orders=orders, nodes=NODES, graphs=WINDOW,
               threads=1, device="cpu", **meta)
    guard.write_record(out/"registration.json", reg)
    receipt = {"registration.json": sha256(out/"registration.json")}
    # 以通道数、观测位置数和时间步数推算剩余核时。只看耗时，不看新指标。
    costs = [c.config().width * (c.steps+1) * (5 if c.family == "gin" else 7) for c in matrix()]
    tic = time.process_time()
    for i, case in enumerate(matrix(), 1):
        info = meta["sources"][case.key]
        size = info["batch"]
        folder, row, old = files(base, case, info)
        require(row["versions"] == meta["versions"] and row["batch_size"] == size,
                "原运行软件版本或批量不符")
        model, state = old_model(folder, row, case)
        observed, sites = measure(model, case, batches[size], state)
        order = orders[str(size)]
        try:
            errors = reproduce(observed, old, case.family)
        except ReproductionError as error:
            failure = dict(key=case.key, source=info, commit=commit, order=order,
                           observed=observed, reference=old, violations=error.issues)
            guard.write_record(out/(case.key+".failed.json"), failed_numbers(failure))
            raise
        files(base, case, info)
        name = case.key + ".json"
        result = dict(commit=commit, key=case.key, source=info, order=order,
                      previous=observed, errors=errors, sites=sites)
        guard.write_record(out/name, result)
        receipt[name] = sha256(out/name)
        used = time.process_time()
        forecast = tic + (used-tic) * sum(costs)/sum(costs[:i])
        print(case.key, "复现通过", round(used, 2), round(forecast, 2), flush=True)
        require(used < LIMIT and forecast < LIMIT, "预计或实际核时超限")
    old_registry(base, TRAIN_E, create=False)
    require(not torch.cuda.is_initialized() and source() == commit
            and evidence() == meta and input_file(base, meta) == data, "来源发生变化")
    require({p.name for p in out.iterdir()} == set(receipt) and len(receipt) == 62, "输出不齐")
    for name, expected in receipt.items():
        fingerprint(out/name, expected)
    for case in matrix():
        files(base, case, meta["sources"][case.key])
    guard.write_record(out/"seal.json", dict(commit=commit, files=receipt, done_ns=time.time_ns(),
                                              cpu_seconds=time.process_time()))
    print("完成封存", sha256(out/"seal.json"), flush=True)


if __name__ == "__main__":
    main()
