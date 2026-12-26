"""04j · 训练前后、开 H 前、封存后与本地归档共用的完整性校验。"""
import re

import gin_recovery as recovery
from direct_export import read
from gin_dose import (CONFIRM, LOCK, PLAN, PLAN_SHA, base_jobs, choose_base, confirm_jobs, panel,
                      screen_jobs, selection)
from gin_dose_budget import estimate
from gin_dose_data import SIZES, SPLIT
from gin_fair import EVIDENCE, INPUT_SHA
from gin_learn import read_row
from gin_mech_probe import unpack_bits
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash, validation_count

TOP = ("profile0", "profile1", "budget", "registration", "base", "panel")
SUB = ("training", "reload", "opened", "holdout")


def hex64(value):
    return bool(re.fullmatch("[a-f0-9]{64}", value))


def budget(root, commit):
    require(lf(PLAN) == PLAN_SHA and lf(EVIDENCE) == INPUT_SHA, "锁定任务或输入凭据变化")
    obs = []
    for index in range(2):
        r = read(root/f"profile{index}.json")
        require(r["commit"] == commit and r["card"] == index and
                all(t["card"] == index for t in r["measured"]), "预检来源或卡号有误")
        obs.extend(r["measured"])
    return dict(commit=commit, plan=PLAN_SHA, plan_commit=LOCK, **estimate(obs))


def registration(root, commit):
    limit = budget(root, commit)
    reg = read(root/"registration.json")
    require(read(root/"budget.json") == limit and limit["feasible"]
            and reg["budget"] == content_hash(limit) and reg["commit"] == commit
            and reg["plan"] == PLAN_SHA and reg["plan_commit"] == LOCK
            and reg["versions"] == read(EVIDENCE)["versions"], "预算、提交或版本不符")
    data = reg["data"]
    require(data["evidence"] == INPUT_SHA and data["seed"] == SPLIT
            and set(data["splits"]) == set(SIZES), "划分登记不符")
    for name, size in SIZES.items():
        item = data["splits"][name]
        expected = {s["file"] for s in read(EVIDENCE)["splits"]
                    if s["split"] == ("val" if name == "V" else "train")}
        require(item["count"] == size and expected == {item["source"]}
                and all(hex64(item[k]) for k in ("file", "indices", "input"))
                and item["nodes"] >= size and item["edges"] > 0, "数据登记不符")
    return reg


def counts(root, jobs, commit):
    return {j.key: validation_count(read_row(root, j, commit)["val_score"]) for j in jobs}


def after_base(root, commit):
    scores = counts(root, base_jobs(), commit)
    return dict(commit=commit, scores=scores, gcn=list(choose_base(scores)))


def after_screen(root, commit):
    base = after_base(root, commit)
    require(read(root/"base.json") == base, "GCN 基础配方有误")
    scores = dict(base["scores"], **counts(root, screen_jobs(base["gcn"]), commit))
    chosen = selection(scores, budget(root, commit)["include_temp"])
    return dict(commit=commit, scores=scores, chosen=chosen,
                groups={name: [j.key for j in jobs] for name, jobs in panel(chosen).items()})


def directory(root, name, jobs):
    expected = {job.key+".json" for job in jobs}
    require({p.name for p in (root/name).iterdir()} == expected, name+" 目录不齐")
    return [f"{name}/{p}" for p in sorted(expected)]


def freeze(root, commit):
    """只读取训练、V 以及重载凭据，此函数不打开 H。"""
    reg = registration(root, commit)
    screen = after_screen(root, commit)
    require(read(root/"panel.json") == screen, "剂量、筛选或确认表不符")
    chosen = screen["chosen"]
    confirm = confirm_jobs(chosen)
    jobs = base_jobs()+screen_jobs(chosen["gcn"])+confirm
    records = [x+".json" for x in TOP]
    records += directory(root, "training", jobs)
    records += directory(root, "reload", confirm)
    require(len(jobs) == len({j.key for j in jobs}) <= 154, "任务重复或越界")
    stamp, extra = None, {}
    if commit == recovery.ORIGINAL or (root/"incident.json").exists():
        require(commit == recovery.ORIGINAL and len(jobs) == 154 and len(confirm) == 96
                and recovery.KEYS <= {j.key for j in confirm}, "续接对象不符")
        extra = recovery.binding(root)
        stamp = read(root/"incident.json")
        records.append("incident.json")
    inits, streams, weights = {}, {}, set()
    last = 0
    for j in jobs:
        r = read_row(root, j, commit)
        require(r["registration"] == content_hash(reg) and r["inner_split"] == SPLIT
                and r["versions"] == reg["versions"] and hex64(r["last_sha256"])
                and hex64(r["weights_sha256"]) and r["card"] == (j.seed-1) % 2
                and r["windows"][0][1] >= reg["start_ns"]
                and r["windows"][0][0] == r["card"] and len(r["shuffle"]) == r["epochs"],
                "训练轨迹未绑定 "+j.key)
        recovery.check_row(r, stamp)
        last = max(last, r["windows"][-1][2])
        require(inits.setdefault((j.family, j.seed), r["init"]) == r["init"],
                "同骨架同编号的初始参数变化")
        for epoch, digest in enumerate(r["shuffle"]):
            require(streams.setdefault((j.seed, epoch), digest) == digest, "打乱随机流变化")
        weights.add(r["weights_sha256"])
        if j.seed in CONFIRM:
            probe = read(root/"reload"/(j.key+".json"))
            require(type(probe["train"]) is int and 0 <= probe["train"] <= SIZES["T"] and
                    probe == dict(key=j.key, training=content_hash(r), weights=r["weights_sha256"],
                                  epoch=r["selected_epoch"], val=validation_count(r["val_score"]),
                                  train=probe["train"], card=r["card"]), "V 重载或 T 复测不符")
    require(len(weights) == len(jobs), "不同训练的权重指纹重合")
    files = {name: lf(root/name) for name in records}
    if stamp is not None:
        recovery.originals(files)
        require(last >= stamp["start_ns"] or all(
            read_row(root, j, commit)["recovery"]["done"] for j in recovery.JOBS),
            "恢复期间未发现应有的训练")
    return dict(commit=commit, files=files, **extra,
                train_end_ns=last, count=len(jobs), holdout_count=len(confirm))


def verify_frozen(root, commit):
    frozen = read(root/"frozen.json")
    expected = freeze(root, commit)
    started = read(root/"incident.json")["start_ns"] if "incident" in expected else 0
    require(frozen["frozen_ns"] > max(expected["train_end_ns"], started)
            and frozen == dict(expected, frozen_ns=frozen["frozen_ns"]), "冻结清单不一致")
    return frozen


def finish(root, commit):
    frozen = verify_frozen(root, commit)
    chosen = read(root/"panel.json")["chosen"]
    jobs = confirm_jobs(chosen)
    files = dict(frozen["files"])
    names = ["frozen.json"]+directory(root, "opened", jobs)+directory(root, "holdout", jobs)
    for name in names:
        files[name] = lf(root/name)
    last = frozen["frozen_ns"]
    for j in jobs:
        r = read_row(root, j, commit)
        entry = read(root/"opened"/(j.key+".json"))
        value = read(root/"holdout"/(j.key+".json"))
        require(entry == dict(key=j.key, frozen=content_hash(frozen), training=content_hash(r),
                              weights=r["weights_sha256"], epoch=r["selected_epoch"],
                              card=r["card"], start_ns=entry["start_ns"])
                and value == dict(**entry, correct=value["correct"], bitmap=value["bitmap"],
                                  done_ns=value["done_ns"])
                and frozen["frozen_ns"] < entry["start_ns"] < value["done_ns"]
                and int(unpack_bits(value["bitmap"]).sum()) == value["correct"], "H 证据不符")
        last = max(last, value["done_ns"])
    extra = recovery.binding(root) if "incident" in frozen else {}
    return dict(commit=commit, files=files, **extra, count=frozen["count"], holdout_count=len(jobs),
                done_ns=last)
