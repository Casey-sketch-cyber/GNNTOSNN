"""只释放 H。每个模型只使用本折已锁的检查点，封存无标签预测。"""
import os
import sys

import numpy as np
import torch

from countgin.base import (FOLDS, canonical, check, digest, load_json, need, read_pack,
                           record, save_pack, stamp)
from countgin.isolation import metadata, names, release
from countgin.runtime import compare
from countgin.schedule import check_gpu, schedule
from . import access, fitting, inputs, race, statistics_b, traditional
from .gate import DATA, configure, environment, official
from .recipes import ALL, CLASSIC, NETS, REPEATS, SCREEN, ledger


def order():
    return {f"{k}-{f}-{role}": (k, f, role, f % 2 if role == "net" else None)
            for k in DATA for f in FOLDS for role in ("net", "cpu")}


def members(role):
    need(role in ("net", "cpu"), "推断角色")
    return NETS+("original",) if role == "net" else CLASSIC


def fitted(auth, thorough):
    base = access.home()
    results = load_json(base/"reports/fitted.json", auth["fitted"])
    need(results["commit"] == auth["trainer"] and results["lock"] == auth["lock"]
         and canonical(results["recipes"]) == canonical(ledger())
         and canonical(results["jobs"]) == canonical(race.order()), "拟合版本")
    if thorough:
        key = access.previous("fit", auth["trainer"])
        need(key["lock"] == auth["lock"] and key["partition"] == auth["partition"],
             "拟合准入")
        folder = base/"fit"
        old = load_json(folder/"started.json", results["first"])
        need(all(results[k] == v for k, v in old.items()), "拟合开始记录")
        merged = race.collect(folder, auth["trainer"])
        need(all(results[k] == v for k, v in merged.items()), "拟合汇总变化")
    return results


def package(data, m, n, c):
    seeds = (SCREEN,) if m in CLASSIC else REPEATS
    need([r["seed"] for r in data] == list(seeds), "种子或排列")
    out = np.stack([r["labels"] for r in data])
    need(out.shape == (len(seeds), n) and out.dtype == np.int64 and
         out.min() >= 0 and out.max() < c, "预测维度")
    return out.astype(np.int16)


@torch.no_grad()
def neural(cls, key, stem, fit_root, trainer, fold, h, device):
    need("y" not in h and len(h["n"]) == fold["n"], "H 应无标签")
    banks = {a: inputs.fixed_batches(con(h, device))
             for a, con in enumerate((inputs.Bank, inputs.AuthorBank))}
    stored, predictions = {}, {}
    for m in members("net"):
        family = "gin" if m == "original" else m
        rows = []
        for rec in fold["selected"][m]:
            index = (family, rec["cell"], rec["seed"])
            need(rec["method"] == family, "模型家族")
            if index in stored:
                original, result = stored[index]
                need(m == "original" and original == rec, "错误复用")
            else:
                path = fit_root/(stem+family)/rec["file"]
                net, cfg = fitting.reload(cls, path, rec, trainer, key, device)
                scores = fitting.infer(net, cfg, banks[cfg.author])
                need(scores.shape == (fold["n"], DATA[key][2]), "输出维度")
                result = scores.argmax(1).cpu().numpy()
                stored[index] = (rec, result)
            rows.append(dict(seed=rec["seed"], labels=result))
        predictions[m] = package(rows, m, fold["n"], DATA[key][2])
    need(len(stored) == 3*(7+int(fold["selected"]["gin"] != fold["selected"]["original"])),
         "每份独立权重恰好一次")
    return predictions


def cpu(lib, key, stem, fit_root, fold, t, h):
    need("y" not in h and len(h["n"]) == fold["n"] and len(t["n"]) == fold["nt"], "H 与 T")
    chosen = {m: fold["selected"][m][0] for m in CLASSIC}
    # 只重建参考矩阵，不读取 T 的标签。
    ref = {k: v for k, v in t.items() if k != "y"}
    raw = traditional.infer(lib, ref, h, fit_root/(stem+"cpu"), chosen)
    results = {}
    for m in CLASSIC:
        results[m] = package([dict(seed=chosen[m]["seed"], labels=raw[m])], m, fold["n"], DATA[key][2])
    return results


def worker(location, unit):
    ver, auth = access.frozen("predict")
    base = access.home()
    root = base/"blind"
    need(str(root) == location and unit in order(), "工作单元")
    key, f, role, gpu = order()[unit]
    need(os.environ["CUDA_VISIBLE_DEVICES"] == ("" if gpu is None else str(gpu)), "分配显卡")
    start = load_json(root/"started.json")
    need(start["commit"] == ver and start["fitted"] == auth["fitted"], "启动来源")
    compare(start["environment"], environment())
    results = fitted(auth, False)
    fold = results["datasets"][key][f]
    need(fold["fold"] == f and set(fold["selected"]) == set(ALL), "所选模型")
    record(root/(unit+".claim"), dict(started=stamp(), worker=unit))
    raw, files, opened = access.inputs(role, key, f)
    stem = f"{key}-{f}-"
    if role == "net":
        device = configure()
        cls, _ = official()
        preds = neural(cls, key, stem, base/"fit", auth["trainer"], fold, raw["H"], device)
    else:
        preds = cpu(access.kernel_path(), key, stem, base/"fit", fold, raw["T"], raw["H"])
    need(opened == set(files) and set(preds) == set(members(role)), "角色与预测名单")
    p = root/(unit+".npz")
    sha = save_pack(p, preds)
    other = read_pack(p, sha)
    need(other.keys() == preds.keys() and
         all(np.array_equal(preds[m], other[m]) for m in preds), "写入后变化")
    doc = root/(unit+".json")
    info = record(doc, dict(commit=ver, fitted=auth["fitted"], unit=unit, gpu=gpu,
                            files=files, opened=sorted(opened), closed=stamp(), sha=sha))
    doc.chmod(0o400)
    print("sealed", unit, info, flush=True)


def predictions(folder, k, f, hashes, fold):
    out = {}
    for role in ("net", "cpu"):
        u = f"{k}-{f}-{role}"
        path = folder/(u+".npz")
        need(metadata(path)[-1] == 0o400, "预测权限")
        data = read_pack(path, hashes[u])
        need(set(data) == set(members(role)), "预测成员")
        out.update(data)
    statistics_b.validate(out, fold["n"], DATA[k][2])
    if fold["selected"]["gin"] == fold["selected"]["original"]:
        need(np.array_equal(out["gin"], out["original"]), "原四格复用错误")
    return out


def collect(root, version, fitted_sha, results):
    docs, packets = {}, {}
    manifest = access.partition()["datasets"]
    jobs = order()
    need(len(jobs) == 40 and {p.stem for p in root.glob("*.npz")} == set(jobs)
         and {p.stem for p in root.glob("*.json")} == set(jobs) | {"started"}, "推断清单")
    for u, (k, f, role, gpu) in jobs.items():
        ref = {p: manifest[k]["files"][p.split("/")[1]] for p in names(k, f, role)}
        obj, docs[u] = access.frozen_log(root, u)
        need(obj["files"] == ref and obj["opened"] == sorted(ref) and obj["commit"] == version
             and obj["fitted"] == fitted_sha and obj["unit"] == u and obj["gpu"] == gpu,
             "推断访问或训练版本")
        packets[u] = obj["sha"]
    for k in DATA:
        for f in FOLDS:
            predictions(root, k, f, packets, results["datasets"][k][f])
    return dict(docs=docs, packets=packets)


def main():
    version, auth = access.frozen("predict")
    base = access.home()
    env = access.parent_env()
    fitted_info = fitted(auth, True)
    need(env == fitted_info["environment"] and access.secure("HY") == fitted_info["sealed"],
         "环境变化或 H/Y 非首次开启")
    h, y = access.secure("H"), access.secure("Y")
    access.kernel_path()
    prior = access.partition()
    for k in DATA:
        for f in FOLDS:
            name = f"T{f}.npz"
            check(base/"organize"/k/name, prior["datasets"][k]["files"][name])
    devices = check_gpu()
    root = base/"blind"
    root.mkdir(mode=0o700)
    info = dict(commit=version, started=stamp(), devices=devices, environment=env,
                lock=auth["lock"], trainer=auth["trainer"], fitted=auth["fitted"], labels=y, h=h)
    first = record(root/"started.json", info)
    paths = [base/"organize"/p for p in h]
    release(paths, True)
    try:
        schedule("predict", root, "authorgin.blind", root, order())
    finally:
        release(paths, False)
    sealed = access.closed_again("H", h)
    meta = collect(root, version, auth["fitted"], fitted_info)
    need(y == access.secure("Y") and digest(root/"started.json") == first, "Y 已动或来源不符")
    print(record(base/"reports/predicted.json",
                 dict(**info, first=first, closed=stamp(), sealed=sealed, **meta)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(*sys.argv[1:])
