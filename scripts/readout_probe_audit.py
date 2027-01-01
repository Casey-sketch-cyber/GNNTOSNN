"""探针的清单复核。除可选的系数文件比对外，也能从匿名 JSON 独立复查。"""
import math
from pathlib import Path

from direct_export import read
from gin_dose_audit import directory, hex64
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash
import readout_audit as fit_audit
from readout_data import OLD_REG
from readout_model import LOCK, PLANS
from readout_probe import (EPOCHS, HISTORIC, INNER, TRAIN, family, load_arrays, tasks, unpack)
from readout_ridge import GRID, LINEAR, NEIGHBOR, choose, fingerprint
from readout_trial import validate_tests

APPROVAL = Path("tasks/04o-training-reviewed.json")
WIDTHS = dict(m0=146, branches=146, sum=146, separate=730, B=3796, T=4234, P=4234)


def approved(fit):
    doc = read(APPROVAL)
    require(doc["commit"] == TRAIN and doc["plans"] == PLANS and doc["plan_commit"] == LOCK
            and doc["split_sha256"] == lf(fit/"data.json")
            and doc["screen_sha256"] == lf(fit/"screen.json")
            and doc["profile"]["extra"] is True and read(fit/"budget.json")["extra"] is True
            and all(doc["profile"]["files"][n] == lf(fit/n)
                    for n in ("profile0.json", "profile1.json", "budget.json")), "预检与批准不符")


def validate_plan(fit, reg, commit):
    approved(fit)
    frozen = fit_audit.verified(fit, TRAIN)
    group, _ = fit_audit.registration(fit, TRAIN, "confirm")
    probes = tasks(group)
    require(reg["commit"] == commit and reg["train"] == TRAIN and reg["lock"] == LOCK
            and reg["approval"] == lf(APPROVAL) and reg["plans"] == PLANS
            and reg["historic"] == HISTORIC and lf(OLD_REG.parent/"frozen.json") == HISTORIC
            and reg["frozen"] == content_hash(frozen) and reg["start_ns"] > frozen["frozen_ns"]
            and reg["jobs"] == [j.key for j in probes] and len(probes) in (56, 72)
            and hex64(reg["library"]) and hex64(reg["code"]), "探针登记、代码或训练来源不符")
    return probes


def validate_activity(act, n):
    require(set(act) == {"edge_counts", "rms"} and len(act["edge_counts"]) == len(act["rms"]) == 4,
            "活动量字段异常")
    for counts, rms in zip(act["edge_counts"], act["rms"], strict=True):
        require(len(counts) == 5 and all(type(v) is int for v in counts)
                and counts[0] == 146*n and 0 <= counts[1] <= counts[0]
                and all(0 <= v <= counts[1] for v in counts[2:]) and len(rms) == 3
                and all(0 <= v <= 1 for v in rms), "统计量越界")


def check_scores(obj):
    require(all(type(obj[k]) is int and 0 <= obj[k] <= n for k, n in (
        ("train", 30000), ("val", 5000))), "拟合或验证分数错误")


def validate_center(changes, before, total=5000):
    require(set(changes) == {"before", "after", "gain", "loss", "changed"}
            and changes["before"] == before
            and all(type(v) is int and 0 <= v <= total for v in changes.values())
            and changes["gain"]+changes["loss"] <= changes["changed"]
            and changes["loss"] <= before and changes["gain"] <= total-before
            and changes["after"] == before+changes["gain"]-changes["loss"], "直达项改判不一致")


def validate_report(fit, reg, job, opening, record, arrays=None):
    mode = family(job)
    prior = OLD_REG.parent if mode == "old" else fit
    row = read(prior/"training"/(job.key+".json"))
    source = read(prior/"reload"/(job.key+".json"))
    require(opening == dict(key=job.key, kind=mode, seed=job.seed, card=(job.seed-1) % 2,
                            commit=reg["commit"], start_ns=record["start_ns"],
                            training=content_hash(row), weights=row["weights_sha256"],
                            train_commit=row["commit"], best=row["selected_epoch"])
            and all(record[k] == v for k, v in opening.items()) and row["card"] == opening["card"]
            and source["training"] == opening["training"] and source["weights"] == opening["weights"]
            and record["val"] == source["val"] and (mode == "old" or record["train"] == source["train"])
            and reg["start_ns"] < record["start_ns"] < record["done_ns"]
            and hex64(record["arrays"]) and hex64(record["parameters_sha256"]),
            "探针来源、输出或记录异常")
    if mode == "old":
        files = read(OLD_REG.parent/"frozen.json")["files"]
        require(all(files[k] == lf(prior/k) for k in ("training/"+job.key+".json",
                                                      "reload/"+job.key+".json")), "旧回执不符")
    check_scores(record)
    if arrays is not None:
        require(fingerprint(arrays) == record["arrays"], "系数与归档不一致")
    if mode == "center":
        validate_center(record["fixed_v"], record["val"])
        require("ridge" not in record and "refit" not in record, "线性头混入其他训练")
        if arrays is not None:
            require(set(arrays) == {"matrix", "m0mean"} and arrays["matrix"].shape == (146, 10)
                    and arrays["m0mean"].shape == (146,), "直达项形状错误")
        return
    expected = LINEAR+(NEIGHBOR if mode == "sync" else ())
    require(set(record["ridge"]) == set(expected) and record["inner"]["seed"] == INNER
            and all(hex64(record["inner"][k]) for k in ("learn", "select")), "探针缺漏")
    for name in expected:
        item = record["ridge"][name]
        check_scores(item)
        require(item["features"] == WIDTHS[name] and 0 <= item["used"] <= item["features"]
                and item["penalties"] == list(GRID) and max(item["correct"]) <= 3000
                and item["selected"] == choose(item["correct"]) and hex64(item["fingerprint"])
                and item["boundary"] is (item["selected"] in (min(GRID), max(GRID))),
                "岭选择或特征数不符")
        if arrays is not None:
            params = unpack(arrays, name)
            d = WIDTHS[name]
            require(fingerprint(params) == item["fingerprint"]
                    and {k: p.shape for k, p in params.items()} == dict(
                        mean=(d,), rate=(10,), scale=(d,), weights=(d, 10)), "岭模型散列或维数不符")
    if mode == "sync":
        require(record["checks"] == 3 and 0 <= record["direct_error"] <= 1.e-11, "逐图直算未过")
        parts = read(fit/"data.json")["splits"]
        for k in ("R", "V"):
            validate_activity(record["activity_"+k.lower()], parts[k]["edges"])
    else:
        validate_center(record["fixed_v"], record["ridge"]["sum"]["val"])
        require(set(record["refit"]) == ({"original", "continuous"} if job.steps else {"original"}),
                "旧模型的重拟合头不全")
        require(len({(s["parameters"], s["initial"], s["shuffle"])
                     for s in record["refit"].values()}) == 1, "原头和连续头未配对")
        for result in record["refit"].values():
            check_scores(result)
            require(len(result["loss"]) == result["epochs"] == EPOCHS and result["seed"] == job.seed
                    and result["parameters"] == 13765 and result["lr"] == .004 and result["batch"] == 128
                    and all(hex64(result[k]) for k in ("initial", "trained", "shuffle"))
                    and all(math.isfinite(v) and v >= 0 for v in result["loss"]), "重拟合记录不符")


def freeze(fit, output, commit, *, models=False):
    reg = read(output/"registration.json")
    group = validate_plan(fit, reg, commit)
    ready = read(output/"ready.json")
    require(content_hash(ready) == reg["trial"] and ready["commit"] == commit
            and ready["compiled"] == reg["library"] and ready["code"] == reg["code"]
            and ready["peak_sum"] == validate_tests(ready["tests"], commit, ready["available"])
            and ready["done_ns"] < reg["start_ns"], "演练记录与探针登记不符")
    names = ["registration.json", "ready.json"]
    names += directory(output, "opened", group)+directory(output, "reports", group)
    last, splits = {}, set()
    for i, job in enumerate(group):
        entry = read(output/"opened"/(job.key+".json"))
        record = read(output/"reports"/(job.key+".json"))
        arrays = load_arrays(output/"parameters"/(job.key+".npz"),
                             record["parameters_sha256"]) if models else None
        validate_report(fit, reg, job, entry, record, arrays)
        if "inner" in record:
            splits.add(content_hash(record["inner"]))
        key = entry["card"], (i//2) % 4
        require(last.get(key, 0) < entry["start_ns"], "同路探针时段重叠")
        last[key] = record["done_ns"]
    require(len(splits) == 1, "探针分割不统一")
    return dict(files={n: lf(output/n) for n in names}, count=len(group), commit=commit,
                train=TRAIN, finish_ns=max(last.values()), frozen=reg["frozen"])


def verified(fit, output, commit, *, models=False):
    result = freeze(fit, output, commit, models=models)
    meta = read(output/"frozen.json")
    require(meta["frozen_ns"] > result["finish_ns"] and meta == dict(
        result, frozen_ns=meta["frozen_ns"]), "探针清单与冻结不符")
    return meta
