"""04m 训练前、开 H 前和封存后的独立清单校验。只读 JSON，不打开历史模型或数据。"""
from pathlib import Path

import gin_dose_audit as dose
from direct_export import read
from gcn_scale import LOCK, PLAN, PLAN_SHA, PRIOR, SEAL, check_initial, jobs
from gcn_scale_budget import estimate, previous
from gin_dose import CONFIRM, LOCK as J_LOCK, panel
from gin_dose_data import SIZES
from gin_fit import J_REPORT, PREVIOUS
from gin_fit_audit import bind, compare_data, valid_trajectory
from gin_fit_stats import sealed
from gin_learn import read_row
from gin_mech_probe import unpack_bits
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash, validation_count

OLD = J_REPORT/"records"
TOP = ("origin", "profile0", "profile1", "budget", "registration")


def legacy():
    old, receipt, seal = sealed(J_REPORT, Path("tasks/04j-reviewed.json"), J_LOCK)
    require(old == OLD and receipt["seal"] == SEAL and seal == dose.finish(old, PREVIOUS),
            "04j 历史归档与锁定封存不符")
    selected = read(old/"panel.json")["chosen"]
    require(selected["gcn"] == [4, 1] and selected["doses"]["gcn-a"] == 20
            and selected["doses"]["gcn-s"] == 10, "04j GCN 基础配方或剂量不符")
    source = bind(old)
    # 04k 绑定函数默认提取 GIN 计时。本次只看 GCN 四路。
    source["previous"] = previous(old)
    return source


def budget(root, commit):
    start = read(root/"origin.json")
    require(lf(PLAN) == PLAN_SHA and start["commit"] == commit and start["lock"] == LOCK
            and start["plan"] == PLAN_SHA and start["prior"] == legacy()
            and start["prior"]["done_ns"] < start["start_ns"], "任务或绑定来源变化")
    inputs = []
    for card in (0, 1):
        r = read(root/f"profile{card}.json")
        require(r["commit"] == commit and r["card"] == card
                and start["start_ns"] < r["start_ns"] < r["end_ns"], "合成计时登记错误")
        inputs.append(r["measured"])
    return dict(commit=commit, origin=content_hash(start), **estimate(start["prior"]["previous"], inputs))


def registration(root, commit):
    b = budget(root, commit)
    prior = read(root/"origin.json")["prior"]
    reg = read(root/"registration.json")
    require(b == read(root/"budget.json") and b["feasible"] and reg["commit"] == commit
            and reg["plan"] == PLAN_SHA and reg["plan_commit"] == LOCK
            and reg["versions"] == prior["versions"] and reg["budget"] == content_hash(b)
            and reg["start_ns"] > max(read(root/f"profile{i}.json")["end_ns"] for i in (0, 1)),
            "训练登记、版本或预算不一致")
    compare_data(reg["data"], prior["data"])
    return reg


def prior_jobs():
    groups = panel(read(OLD/"panel.json")["chosen"])
    return {tag: groups[name] for tag, name in PRIOR.items()}


def check_previous(initial, streams):
    for group in prior_jobs().values():
        require(tuple(j.seed for j in group) == CONFIRM, "旧编号不一致")
        for job in group:
            row = read_row(OLD, job, PREVIOUS)
            require(row["init"] == initial[str(job.seed)]["common"], "与原初值不一致")
            for i, value in enumerate(row["shuffle"]):
                require(streams.setdefault((job.seed, i), value) == value, "与原打乱顺序不一致")


def freeze(root, commit):
    reg = registration(root, commit)
    require(reg["initial"] == check_initial(), "无法逐位重建初值")
    group = jobs()
    require(len(group) == len(set(j.key for j in group)) == 56, "模型重复或遗漏")
    names = [k+".json" for k in TOP]
    for sub in ("training", "reload"):
        names.extend(dose.directory(root, sub, group))
    streams, weights, last = {}, set(), {}
    check_previous(reg["initial"], streams)
    for job in group:
        row = valid_trajectory(root, job, commit, reg, streams)
        probe = read(root/"reload"/(job.key+".json"))
        require(type(probe["train"]) is int and 0 <= probe["train"] <= SIZES["T"]
                and probe == dict(key=job.key, training=content_hash(row), weights=row["weights_sha256"],
                                  epoch=row["selected_epoch"], val=validation_count(row["val_score"]),
                                  train=probe["train"], card=row["card"]), "重载不符")
        weights.add(row["weights_sha256"])
        _, begin, end = row["windows"][0]
        require(last.get(job.seed, 0) < begin < end, "同编号训练次序不符")
        last[job.seed] = end
    require(len(weights) == len(group), "出现相同权重文件")
    return dict(commit=commit, files={n: lf(root/n) for n in names}, count=len(group),
                train_end_ns=max(last.values()), previous_seal=SEAL)


def verified(root, commit):
    frozen = read(root/"frozen.json")
    actual = freeze(root, commit)
    require(frozen["frozen_ns"] > actual["train_end_ns"]
            and frozen == dict(actual, frozen_ns=frozen["frozen_ns"]), "冻结与记录不符")
    return frozen


def finish(root, commit):
    frozen = verified(root, commit)
    files = dict(frozen["files"])
    group = jobs()
    for name in ["frozen.json"]+dose.directory(root, "opened", group)+dose.directory(root, "holdout", group):
        files[name] = lf(root/name)
    last = [frozen["frozen_ns"]]*2
    for job in group:
        row = read_row(root, job, commit)
        start = read(root/"opened"/(job.key+".json"))
        h = read(root/"holdout"/(job.key+".json"))
        card = row["card"]
        require(start == dict(key=job.key, frozen=content_hash(frozen), training=content_hash(row),
                              weights=row["weights_sha256"], epoch=row["selected_epoch"],
                              card=card, start_ns=start["start_ns"])
                and h == dict(**start, correct=h["correct"], bitmap=h["bitmap"], done_ns=h["done_ns"])
                and last[card] < start["start_ns"] < h["done_ns"] and type(h["correct"]) is int
                and int(unpack_bits(h["bitmap"]).sum()) == h["correct"], "留出次序、回执或位图错误")
        last[card] = h["done_ns"]
    return dict(commit=commit, files=files, count=len(group), done_ns=max(last), previous_seal=SEAL)
