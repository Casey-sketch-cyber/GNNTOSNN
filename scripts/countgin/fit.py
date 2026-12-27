"""拟合阶段。进程内只打开一次本折 T、V，不接触其他折的包或成绩。"""
import os
import sys
from pathlib import Path

import numpy as np

from .base import HERE, check, digest, guarded, load_json, need, record, stamp
from .isolation import (CLOSED, MANIFEST, get_manifest, log_opens, open_inputs, seal_state,
                        sources)
from .runtime import compare, versions
from .schedule import GROUPS, assignment, check_gpu, schedule
from .spec import CLASSIC, CONFIRM, SCREEN


def fit_family(folder, key, family, packs, lib, *, device="cuda"):
    from .learn import select

    def mark(name, t):
        need(not (folder.parent/"STOP").exists(), "另一工作进程报告异常")
        record(folder/(name+".json"), t)
        print(name, "ok", flush=True)

    def finish(method, selected, models):
        record(folder/(method+".lock"), {"selected": selected, "models": models})

    t, v = packs["T"], packs["V"]
    nt, nv = len(t["y"]), len(v["y"])
    if family == "cpu":
        from .classic import fit_classic, matrices

        for method, xt, xv in matrices(lib, t, v, True):
            trial = []
            for cfg in range(4):
                name = f"{method}-{SCREEN}-{cfg}"
                result = fit_classic(method, xt, t["y"], xv, v["y"], cfg, folder/(name+".bin"))
                mark(name, result)
                trial.append(result)
            choice = select(trial)
            finish(method, choice, [trial[choice]["file"]])
    else:
        from .batch import Bank
        from .learn import fit_net

        train, valid = Bank(t, key, device), Bank(v, key, device)
        for method in GROUPS[family]:
            trial = []
            for cfg in range(4):
                name = f"{method}-{SCREEN}-{cfg}"
                result = fit_net(key, method, cfg, SCREEN, train, valid, folder/(name+".pt"))
                mark(name, result)
                trial.append(result)
            choice = select(trial)
            models = []
            for seed in CONFIRM:
                name = f"{method}-{seed}-{choice}"
                result = fit_net(key, method, choice, seed, train, valid, folder/(name+".pt"))
                mark(name, result)
                models.append(result["file"])
            finish(method, choice, models)
    return {"train": nt, "valid": nv, "majority": int(np.bincount(t["y"]).max())}


def worker(s, unit):
    out = s/"private/fit01"
    head, approval = guarded("fit2", "05b-fit2-approved.json", [HERE/"fit.py"])
    started = load_json(out/"start.json")
    need(started["version"] == head and approval["manifest"] == MANIFEST, "未放行")
    env = versions(get_manifest(s)["packages"])
    compare(started["environment"], env)
    key, fold, family, dev = assignment("fit")[unit]
    need(os.environ["CUDA_VISIBLE_DEVICES"] == ("" if dev is None else str(dev)), "显卡选择")
    if dev is not None:
        import torch
        need(torch.cuda.device_count() == 1 and torch.cuda.get_device_name() == "NVIDIA RTX 6000D",
             "须单张指定 GPU")
    folder = out/unit
    folder.mkdir(mode=0o700)
    allowed = sources(s, key, fold, "fit")
    opened = log_opens(s, allowed)
    packs = open_inputs(s, key, fold, "fit", allowed)
    info = {"version": head, "inputs": allowed, "device": dev, "unit": unit, "start": stamp()}
    lib = check(out/"kernel05b.so", started["kernel"])
    info.update(fit_family(folder, key, family, packs, lib))
    need(opened == set(allowed), "开包记录不同")
    info.update(opened=sorted(opened), finish=stamp(), environment=env)
    record(folder/"receipt.json", info)


def preflight(s, approval):
    need((s/"reports").is_dir() and not (s/"reports/fitted.json").exists()
         and not (s/"private/fit01").exists(), "输出位置不存在或已使用")
    need(approval["manifest"] == MANIFEST and approval["closed"] == CLOSED, "数据清单")
    manifest = get_manifest(s)
    need(manifest["version"] == approval["prepare"], "来源版本")
    env = versions(manifest["packages"], full=True)
    seal_state(s)
    return manifest, env, check_gpu()


def main(s):
    from .audit import audit_run
    from .features import kernel_library

    version, approval = guarded("fit2", "05b-fit2-approved.json", [HERE/"fit.py", HERE/"runtime.py"])
    manifest, env, devices = preflight(s, approval)
    folder = s/"private/fit01"
    folder.mkdir(mode=0o700)
    lib = kernel_library(folder)
    jobs = assignment("fit")
    record(folder/"start.json", {"version": version, "manifest": MANIFEST, "started": stamp(),
                                 "data": manifest["version"], "closed": CLOSED, "jobs": jobs,
                                 "devices": devices, "environment": env, "kernel": digest(lib)})
    schedule("fit", s, "countgin.fit", folder, jobs)
    seal_state(s)
    summary, complete = audit_run(s, folder, version)
    seal_state(s)
    summary["frozen"] = stamp()
    summary["freeze"] = record(folder/"freeze.json", complete)
    print(record(s/"reports/fitted.json", summary), flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 2:
        main(Path(sys.argv[1]).resolve())
    elif len(sys.argv) == 3:
        worker(Path(sys.argv[1]).resolve(), sys.argv[2])
    else:
        raise SystemExit(2)
