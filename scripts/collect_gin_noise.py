"""04h 服务器入口。仅加载训练文件、原 25 份权重及断点，禁止更新或打分。"""
import hashlib
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import direct_guard as guard
import gin_mechanism as mech
import gin_transfer as transfer
import torch
from direct_export import read
from gin_audit import TRAIN as TRAIN_E
from gin_fair import NAME as E_DIR
from gin_fair import registry as old_registry
from gin_learn import check_checkpoint, folders, parameters
from gin_mech_probe import WINDOW, Activities
from gin_mech_run import NAME as F_DIR
from gin_noise import Residuals, require
from gin_noise_sources import LOCK, NODES, E, F, G, evidence, folders_for, lf, matrix
from gin_study import content_hash
from gin_transfer_run import NAME as G_DIR
from torch_geometric.data import Batch, Data, InMemoryDataset

from gnn2snn.graphs.datasets import features
from gnn2snn.teachers.state import revision, sha256, versions

DIRECTORIES = {E: E_DIR, F: F_DIR, G: G_DIR}
OUT = "gnntosnn-04h-noise"
BRANCH = "refs/remotes/origin/codex/gin-noise"


def source():
    guard.check_sources()
    for name, mod in tuple(sys.modules.items()):
        if name.startswith("gin_"):
            require(Path(mod.__file__).resolve().parent == Path.cwd() / "scripts", "实现来源错误")
    commit = revision()
    require(subprocess.check_output(["git", "rev-parse", BRANCH], text=True).strip() == commit,
            "运行副本与远端不一致")
    subprocess.run(["git", "merge-base", "--is-ancestor", LOCK, commit], check=True)
    subprocess.run(["git", "diff", "--quiet", LOCK, "--", "src", "configs", "tasks",
                    "results", "scripts", ":(exclude)scripts/*gin_noise*.py"], check=True)
    return commit


def regular(path):
    require(path.resolve(strict=True) == path and path.is_file(), "文件路径越界")
    return path


def fingerprint(path, expected):
    require(sha256(regular(path)) == expected, "来源哈希不符 " + path.name)


def input_file(base, meta):
    path = base / "cache/gnntosnn-stage0/graphs/CIFAR10/processed/train_data.pt"
    fingerprint(path, meta["train_file"])
    return path


def train_batches(path):
    # 直接加载本地训练张量，不调用可触发下载或检查其它划分的构造器。
    ds = InMemoryDataset()
    ds.load(str(path))
    require(len(ds) == 45000 and ds._indices is None, "训练划分不符")
    batches, digest = [], hashlib.sha256()
    for start in range(0, WINDOW, 16):
        graphs = []
        for idx in range(start, start + 16):
            graph = ds[idx]
            graphs.append(Data(x=features(graph, "cifar10-sp"), edge_index=graph.edge_index.long()))
        batch = Batch.from_data_list(graphs)
        require(batch.num_graphs == 16 and batch.x.dtype == torch.float32 and batch.y is None,
                "评估输入必须无标签")
        for part in (batch.x, batch.edge_index, batch.ptr):
            digest.update(part.contiguous().numpy().tobytes())
        batches.append(batch)
    require(len(batches) == 32 and sum(b.num_nodes for b in batches) == NODES, "图或节点数不符")
    return batches, digest.hexdigest()


def files(base, case, info):
    train_root, job = folders_for(case)
    probe_root = G if train_root == G else F
    remote = base / DIRECTORIES[probe_root]
    for name in ("seal.json", "registration.json"):
        fingerprint(remote / name, lf(probe_root / name))
    external = regular(base / (DIRECTORIES[probe_root]+".register.json"))
    require(read(external) == read(remote / "registration.json"), "内、外登记不一致")
    record = remote / "probes" / (case.key + ".json")
    fingerprint(record, info["probe"])
    folder, path = folders(base / DIRECTORIES[train_root], job)
    row = read(regular(path))
    require(content_hash(row) == info["training"], "训练记录不符")
    fingerprint(folder / "best.pt", info["weights"])
    fingerprint(folder / "last.pt", info["last"])
    return folder, row, read(record)["activities"]


def old_model(folder, row, case):
    state = check_checkpoint(folder, row)
    torch.default_generator.manual_seed(case.seed)
    build = transfer.build if isinstance(case, transfer.Transfer) else mech.build
    model = build(case, case.config())
    require(parameters(model) == (row["parameters"], row["init"]), "初始化不符")
    model.load_state_dict(state, strict=True)
    return model.eval(), state


class ReproductionError(ValueError):
    def __init__(self, issues):
        super().__init__(f"复现检查未通过，共 {len(issues)} 项，停止并复核")
        self.issues = issues


def reproduce(now, old):
    """收齐所有偏差。失败时保留诊断所需的旧格式统计，不暴露新指标。"""
    issues = []
    worst = dict(absolute=0., relative_to_limit=0., rate=0., tv=0.)

    def check(error, limit, key, name):
        if not (0 <= error <= limit):
            issues.append(dict(layer=key, metric=name, error=error, limit=limit))

    if now["graphs"] != old["graphs"] or old["graphs"] != WINDOW:
        issues.append(dict(metric="graphs"))
    for section, width in (("layers", 21), ("blocks", 5)):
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


def failed_numbers(value):
    if isinstance(value, dict):
        return {k: failed_numbers(v) for k, v in value.items()}
    if isinstance(value, list):
        return [failed_numbers(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def verify_or_stop(out, key, source_info, commit, order, observed, old):
    try:
        return reproduce(observed, old)
    except ReproductionError as error:
        failure = dict(key=key, source=source_info, commit=commit, order=order,
                       observed=observed, reference=old, violations=error.issues)
        guard.write_record(out/(key+".failed.json"), failed_numbers(failure))
        raise


@torch.no_grad()
def measure(model, case, batches, state):
    trace = Residuals(model, case.steps)
    acts = Activities(model, case.variant)
    rng = torch.get_rng_state().clone()
    try:
        for batch in batches:
            require(torch.isfinite(model(batch)).all(), "评估输出出现非有限值")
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
    batches, order = train_batches(data)
    reg = dict(commit=commit, start_ns=start, order=order, nodes=NODES, batches=len(batches),
               threads=1, device="cpu", **meta)
    guard.write_record(out/"registration.json", reg)
    receipt = {"registration.json": sha256(out/"registration.json")}
    for case in matrix():
        info = meta["sources"][case.key]
        folder, row, old = files(base, case, info)
        require(row["versions"] == meta["versions"], "原运行软件版本不符")
        model, state = old_model(folder, row, case)
        observed, moments = measure(model, case, batches, state)
        errors = verify_or_stop(out, case.key, info, commit, order, observed, old)
        files(base, case, info)
        name = case.key + ".json"
        result = dict(commit=commit, key=case.key, source=info, order=order,
                      previous=observed, errors=errors, blocks=moments)
        guard.write_record(out/name, result)
        receipt[name] = sha256(out/name)
        print(case.key, "复现通过", flush=True)
    old_registry(base, TRAIN_E, create=False)
    require(not torch.cuda.is_initialized() and source() == commit
            and evidence() == meta and input_file(base, meta) == data, "来源发生变化")
    require({p.name for p in out.iterdir()} == set(receipt) and len(receipt) == 26, "输出不齐")
    for name, fingerprint_expected in receipt.items():
        fingerprint(out/name, fingerprint_expected)
    for case in matrix():
        files(base, case, meta["sources"][case.key])
    guard.write_record(out/"seal.json", dict(commit=commit, files=receipt, done_ns=time.time_ns()))
    print("完成封存", sha256(out/"seal.json"), flush=True)


if __name__ == "__main__":
    main()
