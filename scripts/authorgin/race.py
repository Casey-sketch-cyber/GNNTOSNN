"""B 的实图拟合只消费本折 T 与 V。每折每个模型家族独立进程。"""
import sys

import numpy as np

from countgin.base import (FOLDS, canonical, check, load_json, need,
                           record, stamp)
from countgin.runtime import compare
from countgin.schedule import check_gpu, schedule
from . import access, audit, fitting, traditional
from .gate import DATA, environment, git, official
from .recipes import ALL, NETS, ledger


def order():
    # 错开各模型，均衡两个库和奇偶折。不因任何成绩变更顺序。
    return {f"{k}-{f}-{model}": (k, f, model, None if model == "cpu" else f % 2)
            for j in range(0, 10, 2)
            for model in ("cpu", "gin", "gt", "gcn", "pna", "sage", "gated", "gat")
            for k in ("r5", "rb")
            for f in (j, j+1)}


def work(version, unit, raw, folder, stop, device, short=None, lib=None):
    key, fold, family, gpu = order()[unit]
    t, v = raw["T"], raw["V"]
    need(set(raw) == {"T", "V"} and "y" in t and "y" in v, "选择阶段角色")
    if family == "cpu":
        result = traditional.fit(lib, t, v, folder, stop)
    else:
        cls, _ = official()
        result = fitting.fit(cls, version, key, family, t, v, folder, device, stop, short)
    return dict(key=key, fold=fold, family=family, gpu=gpu, commit=version,
                nt=len(t["y"]), nv=len(v["y"]), majority=int(np.bincount(t["y"]).max()),
                result=result)


def worker(location, unit):
    version, auth = access.frozen("fit")
    run = access.home()/"fit"
    need(str(run) == location and unit in order(), "工作单元")
    start = load_json(run/"started.json")
    need(start["commit"] == version and start["lock"] == auth["lock"], "训练来源")
    compare(start["environment"], environment())
    key, fold, family, gpu = order()[unit]
    record(run/(unit+".claim"), dict(started=stamp(), worker=unit))
    device = access.worker_device(gpu)
    inputs, files, opened = access.inputs("fit", key, fold)
    result = work(version, unit, inputs, run/unit, run/"STOP", device, lib=access.kernel_path())
    need(opened == set(files), "越权访问")
    path = run/(unit+".json")
    sha = record(path, dict(result, files=files, opened=sorted(opened), closed=stamp()))
    path.chmod(0o400)
    print("sealed", unit, sha, flush=True)


def collect(run, version):
    keys = order()
    need(len(keys) == 160, "任务总数")
    expected = {f"{u}.json" for u in keys}
    need({p.name for p in run.glob("*.json")} == expected | {"started.json"}, "结果缺失")
    datasets = {k: [] for k in DATA}
    receipt, number = {}, 0
    manifest = access.partition()["datasets"]
    for k in DATA:
        for f in FOLDS:
            count = manifest[k]["split"]["fold_n"]
            nv = count[(f+1) % 10]
            nt = DATA[k][1]-count[f]-nv
            majority, selected = None, {}
            for model in (*NETS, "cpu"):
                u = f"{k}-{f}-{model}"
                info, sha = access.frozen_log(run, u)
                need(info["commit"] == version and
                     (info["key"], info["fold"], info["family"], info["gpu"]) == keys[u],
                     "回执来源")
                ref = {f"{k}/{r}{f}.npz": manifest[k]["files"][f"{r}{f}.npz"] for r in "TV"}
                need(ref == info["files"] and sorted(ref) == info["opened"]
                     and (nt, nv) == (info["nt"], info["nv"]), "包记录")
                if majority is None:
                    majority = info["majority"]
                need(majority == info["majority"] and 0 < majority < nt, "标签记录")
                data = info["result"]
                if model == "cpu":
                    rows = audit.verify_classic(data, nt, nv, run/u)
                    number += sum(len(group["rows"]) for group in data.values())
                else:
                    rows = audit.verify_neural(data, model, nt, nv, run/u)
                    number += len(data["rows"])
                need(not set(rows).intersection(selected), "重复计入")
                selected.update(rows)
                receipt[u] = sha
            need(set(selected) == set(ALL), "参赛者不完整")
            datasets[k].append(dict(fold=f, nt=nt, nv=nv, n=count[f], majority=majority,
                                    selected=selected))
    extra = sum(f["selected"]["gin"][0]["cell"] != f["selected"]["original"][0]["cell"]
                for folds in datasets.values() for f in folds)
    need(number == 20*(7*11+2*32+128+8)+3*extra, "总量")
    return dict(receipts=receipt, fits=number, extra=extra, datasets=datasets,
                diagnostics={k: audit.diagnostics(rows) for k, rows in datasets.items()})


def preflight(auth, base, env):
    reports = auth["tests"]
    expected = {"split-test", "operators", "fit-test", "cpu-cost", "chain", "exercise", "gpu-test"}
    found = set()
    for name, sha in reports.items():
        need(name.endswith(".json") and "/" not in name and ".." not in name, "报告名")
        r = load_json(base/"reports"/name, sha)
        tag = name.rsplit("-", 1)[0]
        rev = r["commit"]
        need(tag in expected-found and r["synthetic"] is True and name == f"{tag}-{rev[:10]}.json"
             and len(rev) == 40, "预检类型或重复")
        git("merge-base", "--is-ancestor", rev, auth["lock"])
        reference = env if tag in {"gpu-test", "exercise"} else dict(env, binaries=None)
        need(r["environment"] == reference, "预检环境变动")
        # 早期小测的训练记录后来增加审计和停止检查，最终两次须覆盖当前执行树。
        fixed = {"split-test": ["partition", "check_split"],
                 "operators": ["models", "inputs", "operators", "recipes", "check_ops"],
                 "fit-test": ["check_fit", "inputs", "recipes", "models"],
                 "cpu-cost": ["pressure", "recipes"],
                 "chain": ["audit", "statistics_b", "recipes"]}
        paths = (["scripts/authorgin/"+m+".py" for m in fixed[tag]] if tag in fixed
                 else ["scripts/authorgin", "scripts/author_exercise.py"])
        need(not git("diff", "--name-only", rev, auth["lock"], "--", *paths), "验收后代码变化")
        if tag == "exercise":
            need(r["jobs"] == [160, 40, 20] and r["verified"] is True, "全链演练")
        if tag == "gpu-test":
            need(len(r["activity"]) == 56 and r["extrema"] and
                 sum(x["full"] and x["reloaded"] for x in r["activity"]) == 10, "GPU 验收")
        found.add(tag)
    need(found == expected, "缺预检")


def main():
    ver, auth = access.frozen("fit")
    base = access.home()
    info = access.partition()
    prior = access.secure("HY")
    env = access.parent_env()
    access.kernel_path()
    for k, rec in info["datasets"].items():
        for f in FOLDS:
            for role in "TV":
                n = f"{role}{f}.npz"
                path = check(base/"organize"/k/n, rec["files"][n])
                need(path.stat().st_mode & 0o777 == 0o400, "拟合包权限")
    preflight(auth, base, env)
    devices = check_gpu()
    run = base/"fit"
    run.mkdir(mode=0o700)
    receipt = dict(commit=ver, lock=auth["lock"], started=stamp(), environment=env,
                   devices=devices, sealed=prior, recipes=ledger(), jobs=order())
    first = record(run/"started.json", receipt)
    schedule("fit", run, "authorgin.race", run, order())
    meta = collect(run, ver)
    need(access.secure("HY") == prior and canonical(load_json(run/"started.json", first))
         == canonical(receipt), "拟合时登记变化")
    print(record(base/"reports/fitted.json", dict(**receipt, closed=stamp(), first=first, **meta)))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(*sys.argv[1:])
