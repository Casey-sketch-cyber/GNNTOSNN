"""按一次封存的清单逐模型外推。此阶段没有任何 Y 标签入口。"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from .audit import audit_run
from .base import (DATA, HERE, ROOT, check, digest, guarded, load_json, need, read_pack,
                   record, save_pack, stamp)
from .isolation import (CLOSED, MANIFEST, get_manifest, log_opens, metadata, release,
                        seal_state, sources, transition)
from .runtime import compare, versions
from .schedule import assignment, check_gpu, schedule
from .spec import CLASSIC, CONFIRM, NETS, SCREEN


def authorize():
    version, app = guarded("predict", "05b-predict-approved.json", [HERE/"predict.py"])
    need(app["manifest"] == MANIFEST and app["closed"] == CLOSED, "封存包不匹配")
    before = app["fit"]
    subprocess.run(["git", "merge-base", "--is-ancestor", before, version], check=True, cwd=ROOT)
    paths = ["__init__.py", "base.py", "batch.py", "spec.py", "network.py", "kernel.cpp", "graphs.py",
             "features.py", "classic.py", "learn.py", "synthetic.py", "audit.py", "fit.py",
             "isolation.py", "schedule.py", "runtime.py"]
    subprocess.run(["git", "diff", "--exit-code", "--quiet", before, version, "--",
                    *["scripts/countgin/"+name for name in paths]], check=True, cwd=ROOT)
    need(set(assignment("predict")) == {f"{k}-{i}-{f}" for k in DATA for i in range(10)
                                        for f in ("cpu", "net")}, "推理任务不完整")
    return version, app


def sealed_fit(s, approval):
    fitted = load_json(s/"reports/fitted.json", approval["fitted"])
    fit = s/"private/fit01"
    need(fitted["version"] == approval["fit"] and fitted["freeze"] == approval["freeze"]
         and fitted["start"] == digest(fit/"start.json"), "训练版本或冻结摘要")
    locked = load_json(fit/"freeze.json", approval["freeze"])
    receipt, complete = audit_run(s, fit, approval["fit"])
    need(fitted["frozen"] > fitted["started"] and not (fit/"STOP").exists(), "冻结时序或中止")
    need(complete == locked and all(fitted[k] == v for k, v in receipt.items()), "重建冻结清单")
    return complete


def plans_for(complete, jobs):
    plans = {}
    for unit, (key, fold, family, _) in jobs.items():
        plan = {}
        for method in (CLASSIC if family == "cpu" else NETS):
            entry = complete["models"][f"{key}-{fold}"][method]
            model_list = entry["selected"]
            ids = (SCREEN,) if family == "cpu" else CONFIRM
            need(tuple(t["seed"] for t in model_list) == ids and
                 all(t["config"] == entry["config"] and t["method"] == method for t in model_list),
                 "对象不是入选模型")
            allowed = ("seed", "config", "hash", "file", "method", "degree_log", "weights")
            plan[method] = [{**{k: t[k] for k in allowed if k in t}, "unit": entry["unit"]}
                            for t in model_list]
        plans[unit] = plan
    return plans


def inputs(s, key, fold, family):
    allowed = sources(s, key, fold, family)
    opened = log_opens(s, allowed)
    packs = {}
    for name, sha in allowed.items():
        p = s/"organize"/name
        need(metadata(p)[3] == 0o400, "未开放")
        role = p.name[0]
        if role == "H":
            x = read_pack(p, sha)
            need(set(x) == {"colors", "ptr", "eptr", "edge", "swap"}, "H 有额外字段")
        else:
            need(role == "T" and family == "cpu", "只有核需要本折 T 颜色")
            with np.load(check(p, sha), allow_pickle=False) as a:
                x = {k: a[k] for k in ("colors", "ptr")}
        for a in x.values():
            a.setflags(write=False)
        packs[role] = x
    need(set(allowed) == opened, "打开集合不符")
    return packs, allowed, opened


def once(folder, lib, key, family, packs, plan, device="cuda"):
    need(family in ("cpu", "net") and set(plan) == set(CLASSIC if family == "cpu" else NETS),
         "推理族或方法不符")
    h = packs["H"]
    need("y" not in h and "g" not in h, "不得读标签或分组")
    out = {}
    if family == "cpu":
        from .classic import matrices, predict, reload_model

        for method, _, features in matrices(lib, packs["T"], h, False):
            t, = plan[method]
            state = reload_model(folder/t["unit"]/t["file"], t["hash"])
            out[method] = predict(state, features)[None, :]
    else:
        from .batch import Bank
        from .learn import forward, reload_net
        from .synthetic import setup

        setup()
        bank = Bank(h, key, device)
        need(bank.targets is None, "H 意外带标签")
        for method in NETS:
            rows = []
            for t in plan[method]:
                model = reload_net(folder/t["unit"]/t["file"], t, key, bank)
                rows.append(forward(model, bank).argmax(1).cpu().numpy().astype(np.int32))
            out[method] = np.stack(rows)
    validate(out, family, key, len(h["ptr"])-1)
    return out


def validate(out, family, key, n):
    need(family in ("cpu", "net") and n > 0, "无效任务或样本数")
    required = CLASSIC if family == "cpu" else NETS
    need(set(out) == set(required), "预测方法不全")
    count = 1 if family == "cpu" else len(CONFIRM)
    for x in out.values():
        need(x.shape == (count, n) and x.dtype == np.int32 and
             np.all((x >= 0) & (x < DATA[key][2])), "预测数量、类型或取值")
    return len(required)*count


def worker(s, unit):
    version, app = authorize()
    folder = s/"private/predict01"
    start = load_json(folder/"start.json")
    need(start["version"] == version and start["freeze"] == app["freeze"], "推理未放行")
    env = versions(get_manifest(s)["packages"])
    compare(start["environment"], env)
    key, fold, family, dev = assignment("predict")[unit]
    need(os.environ["CUDA_VISIBLE_DEVICES"] == ("" if dev is None else str(dev)), "设备")
    if dev is not None:
        import torch
        need(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA RTX 6000D",
             "单卡约束")
    side = folder/unit
    side.mkdir(mode=0o700)
    begin = stamp()
    plan = load_json(folder/(unit+".plan"), start["plans"][unit])
    packs, allowed, opened = inputs(s, key, fold, family)
    fit = s/"private/fit01"
    lib = check(fit/"kernel05b.so", start["kernel"])
    predictions = once(fit, lib, key, family, packs, plan)
    need(opened == set(allowed) and not (folder/"STOP").exists(), "开包记录或任务中止")
    seal = save_pack(side/"output.npz", predictions)
    record(side/"receipt.json", {"start": begin, "version": version, "unit": unit,
                                 "device": dev, "inputs": allowed, "opened": sorted(opened),
                                 "predictions": seal,
                                 "plan": start["plans"][unit], "finish": stamp(), "environment": env})


def check_outputs(s, folder, version, plans):
    manifest = get_manifest(s)
    start = load_json(folder/"start.json")
    jobs = assignment("predict")
    need(set(start["plans"]) == set(jobs) == set(plans) and not (folder/"STOP").exists(),
         "任务集合不符")
    root_files = {"start.json", *jobs, *(unit+".log" for unit in jobs),
                  *(unit+".plan" for unit in jobs)}
    if (folder/"sealed.json").exists():
        root_files.add("sealed.json")
    need(start["version"] == version and root_files == {p.name for p in folder.iterdir()}
         and not any(p.is_symlink() for p in folder.iterdir()), "根目录或版本有误")
    receipts, totals = {}, {k: 0 for k in DATA}
    for unit, (key, fold, family, dev) in jobs.items():
        path = folder/unit
        need({f.name for f in path.iterdir()} == {"receipt.json", "output.npz"}, "多余推理文件")
        need(metadata(path/"output.npz")[-1] == 0o400 and metadata(path/"receipt.json")[0] > 0,
             "预测文件权限或类型异常")
        receipt = load_json(path/"receipt.json")
        compare(start["environment"], receipt["environment"])
        plan = load_json(folder/(unit+".plan"), start["plans"][unit])
        need(plan == plans[unit] and receipt["version"] == version and receipt["unit"] == unit and
             receipt["inputs"] == sources(s, key, fold, family) and receipt["device"] == dev and
             receipt["opened"] == sorted(receipt["inputs"]) and
             receipt["plan"] == start["plans"][unit] and
             start["opened"] <= receipt["start"] < receipt["finish"], "推理清单、来源或时序")
        out = read_pack(path/"output.npz", receipt["predictions"])
        n = sum(manifest["datasets"][key]["split"]["fold_classes"][fold])
        totals[key] += validate(out, family, key, n)
        receipts[unit] = {"receipt": digest(path/"receipt.json"), "output": receipt["predictions"]}
    need(all(t == 510 for t in totals.values()), "预测总数")
    return receipts, totals


def main(s):
    version, app = authorize()
    jobs = assignment("predict")
    folder = s/"private/predict01"
    need(not folder.exists() and (s/"reports").is_dir() and
         not (s/"reports/predicted.json").exists(), "已有推理尝试或报告目标异常")
    env = versions(get_manifest(s)["packages"], full=True)
    need(load_json(s/"private/fit01/start.json")["environment"] == env, "训练和推理环境不符")
    seal_state(s)
    plans = plans_for(sealed_fit(s, app), jobs)
    devices = check_gpu()
    need(len(plans) == len(jobs) and not (s/"private/score01").exists(), "阶段错序")
    folder.mkdir(mode=0o700)
    hashes = {unit: record(folder/(unit+".plan"), v) for unit, v in plans.items()}
    paths = transition(s, "H")
    kernel = load_json(s/"private/fit01/start.json")["kernel"]
    try:
        release(paths, True)
        record(folder/"start.json", {"version": version, "plans": hashes, "devices": devices,
                                     "opened": stamp(), "freeze": app["freeze"], "kernel": kernel,
                                     "environment": env})
        schedule("predict", s, "countgin.predict", folder, jobs)
    finally:
        for p in paths:
            p.chmod(0)
    need(all(metadata(p)[3] == 0 for p in paths), "H 未恢复权限")
    seal_state(s, "Y")
    receipts, totals = check_outputs(s, folder, version, plans)
    seal = record(folder/"sealed.json", {"receipts": receipts, "version": version,
                                         "start": digest(folder/"start.json"),
                                         "H_closed": {str(p.relative_to(s)): metadata(p) for p in paths}})
    seal_state(s, "Y")
    print(record(s/"reports/predicted.json", {"start": digest(folder/"start.json"),
                                              "frozen_models": app["freeze"], "sealed": seal,
                                              "version": version, "totals": totals,
                                              "finished": stamp(), "H_closed": True,
                                              "Y_unopened": True, "receipts": receipts}), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        main(Path(sys.argv[1]).resolve())
    elif len(sys.argv) == 3:
        worker(Path(sys.argv[1]).resolve(), sys.argv[2])
    else:
        raise SystemExit(2)
