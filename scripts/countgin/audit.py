"""按登记顺序重建选型、选轮和完整任务集。冻结回执不披露 T/V 表现。"""
import hashlib
import math
import re
from functools import lru_cache

import numpy as np

from .base import BINS, DATA, FOLDS, TAGS, check, digest, load_json, need
from .isolation import CLOSED, MANIFEST, get_manifest, sources
from .runtime import compare, verify_parent
from .schedule import GROUPS, assignment
from .spec import (ALL, CLASSIC, CONFIRM, EPOCHS, FACTOR, NETS, PATIENCE, ROUNDS, SCREEN,
                   SVM, TREE_WAIT, TREES)


def metric_path(t):
    n, loss = t["val"][t["chosen"]-1]
    return n, -loss if loss is not None else 0., -t["config"]


def inspect_curve(t, nv):
    method = t["method"]
    past = t["val"]
    if method in SVM:
        need(t["chosen"] == 1 and len(past) == 1 and past[0][1] is None
             and 0 <= past[0][0] <= nv, "核记录")
        return
    limit, wait = (ROUNDS, TREE_WAIT) if method in TREES else (EPOCHS, PATIENCE)
    best = 0
    key = None
    for i, (n, loss) in enumerate(past, 1):
        need(i <= limit and i-best <= wait and 0 <= n <= nv and math.isfinite(loss)
             and loss >= 0, "轮次越界、早停后续跑或损失异常")
        if key is None or (n, -loss) > key:
            best, key = i, (n, -loss)
    need(best > 0 and best == t["chosen"] and
         (len(past) == limit or len(past)-best == wait or
          (method in TREES and t["terminal"])), "最佳轮或停止判定")


@lru_cache(maxsize=256)
def orders(seed, count):
    obj = hashlib.sha256()
    values = []
    for i in range(1, EPOCHS+1):
        obj.update(np.random.default_rng([seed, i]).permutation(count).tobytes())
        values.append(obj.hexdigest())
    return values


def constraints(t, nt, nv):
    need(0 <= t["train_correct"] <= nt and math.isfinite(t["seconds"]) and t["seconds"] > 0
         and re.fullmatch("[a-f0-9]{64}", t["reload"]), "训练计量或重载错误")
    inspect_curve(t, nv)
    if t["method"] in NETS:
        need(t["order"] == orders(t["seed"], nt)[len(t["val"])-1]
             and np.isfinite(t["train_loss"]) and t["train_loss"] >= 0
             and t["parameters"] > 0, "训练顺序或指标异常")


def read_trial(folder, method, seed, cfg, nt, nv):
    name = f"{method}-{seed}-{cfg}"
    suffix = ".pt" if method in NETS else ".bin"
    t = load_json(folder/(name+".json"))
    need((t["method"], t["config"], t["seed"], t["file"])
         == (method, cfg, seed, name+suffix), "训练配置键不符")
    check(folder/t["file"], t["hash"])
    constraints(t, nt, nv)
    return t


def audit_run(s, root, version):
    from .learn import init_model

    manifest = get_manifest(s)
    start = load_json(root/"start.json")
    verify_parent(manifest["packages"], start["environment"])
    check(root/"kernel05b.so", start["kernel"])
    need(start["version"] == version and start["manifest"] == MANIFEST and
         start["closed"] == CLOSED and start["jobs"] == {k: list(v) for k, v in
                                                         assignment("fit").items()}, "启动登记")
    complete, tasks, initial = {}, {}, {}
    totals = {k: {"net_screen": 0, "net_final": 0, "classic": 0, "models": 0} for k in DATA}
    for unit, (key, fold, family, device) in assignment("fit").items():
        path = root/unit
        receipt = load_json(path/"receipt.json")
        compare(start["environment"], receipt["environment"])
        allowed = sources(s, key, fold, "fit")
        need(receipt["opened"] == sorted(allowed) and receipt["inputs"] == allowed and
             receipt["version"] == version and receipt["unit"] == unit and
             receipt["device"] == device and start["started"] <= receipt["start"] < receipt["finish"],
             "数据读口、版本、设备或时序")
        rows = manifest["datasets"][key]["split"]["fold_classes"]
        v = (fold+1) % 10
        training = np.delete(np.asarray(rows), [fold, v], axis=0).sum(axis=0)
        nt, nv = int(training.sum()), sum(rows[v])
        need((nt, nv, int(training.max())) ==
             (receipt["train"], receipt["valid"], receipt["majority"]), "样本数量")
        pack = complete.setdefault(f"{key}-{fold}", {})
        expected = {"receipt.json"}
        tasks[unit] = digest(path/"receipt.json")
        for method in (CLASSIC if family == "cpu" else GROUPS[family]):
            lock = load_json(path/(method+".lock"))
            expected.add(method+".lock")
            trials = [read_trial(path, method, SCREEN, cfg, nt, nv) for cfg in range(4)]
            best = max(trials, key=metric_path)["config"]
            totals[key]["net_screen" if method in NETS else "classic"] += 4
            if method in NETS:
                final = [read_trial(path, method, seed, best, nt, nv) for seed in CONFIRM]
                trials.extend(final)
                totals[key]["net_final"] += len(final)
            else:
                final = [trials[best]]
            totals[key]["models"] += len(final)
            need(method not in pack and best == lock["selected"] and
                 [t["file"] for t in final] == lock["models"], "选型或确认对象不符")
            for t in trials:
                expected.update((t["file"], t["file"].split(".")[0]+".json"))
                if method in NETS:
                    width = (TAGS if key == "n1" else 1)+1+BINS
                    idx = key, method, t["seed"], t["config"]
                    if idx not in initial:
                        initial[idx] = init_model(key, method, t["config"], t["seed"], width,
                                                  t["degree_log"])[1]
                    need(t["initial"] == initial[idx], "独立初值复建不符")
            pack[method] = {"unit": unit, "config": best, "selected": final,
                            "trials": {t["file"]: digest(path/(t["file"].split(".")[0]+".json"))
                                       for t in trials}}
        need(expected == {p.name for p in path.iterdir()} and not (root/"STOP").exists(),
             "不完整或额外拟合")
    need(all(set(v) == set(ALL) for v in complete.values()) and len(complete) == len(FOLDS)*len(DATA),
         "冻结清单")
    for pack in complete.values():
        for pos in range(len(CONFIRM)):
            paired = [pack[m]["selected"][pos]["initial"] for m in FACTOR+("switch", "broadcast")]
            need(len(set(paired)) == 1, "不成对初值")
    return ({"version": version, "start": digest(root/"start.json"), "manifest": MANIFEST,
             "closed": CLOSED, "environment": start["environment"], "started": start["started"], "tasks": tasks, "totals": totals,
             "H_and_Y_unopened": True, "all_candidates_verified": True},
            {"version": version, "models": complete, "tasks": tasks})
