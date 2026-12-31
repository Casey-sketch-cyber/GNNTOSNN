"""04n 训练、冻结和单次留出清单。复算只使用归档，毋须权重与图。"""
from direct_export import read
from gin_dose_audit import directory, hex64
from gin_learn import read_row
from gin_mech_probe import unpack_bits
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash, validation_count
from if_scale_budget import estimate
from if_scale_data import OLD_SHA, SPLIT
from if_scale_model import (LOCK, PLAN, PLAN_SHA, PROBE, PROBE_RESULT, REPORT, SPLIT_SHA,
                            initial, jobs)

TOP = ("profile0.json", "profile1.json", "budget.json", "registration.json")


def source_data():
    prior = REPORT/"probe"
    info = read(prior/"registration.json")
    require(lf(PLAN) == PLAN_SHA and lf(prior/"registration.json") == SPLIT_SHA
            and lf(prior/"summary.json") == PROBE_RESULT and info["commit"] == PROBE
            and info["previous"] == OLD_SHA and info["data"]["seed"] == SPLIT, "探针来源不符")
    return info


def budget(root, commit):
    records = [read(root/f"profile{card}.json") for card in (0, 1)]
    require(all(rec["commit"] == commit and rec["card"] == card and rec["plan"] == PLAN_SHA
                and rec["start_ns"] < rec["end_ns"] for card, rec in enumerate(records)),
            "预检提交或设备不符")
    return dict(commit=commit, profiles=[content_hash(x) for x in records], **estimate(records))


def make_registration(root, commit, now):
    probe = source_data()
    b = budget(root, commit)
    require(b == read(root/"budget.json") and b["feasible"]
            and all(read(root/f"profile{card}.json")["end_ns"] < now for card in (0, 1)),
            "预算或开跑时间不符")
    return dict(commit=commit, plan=PLAN_SHA, lock=LOCK, versions=probe["versions"],
                data=probe["data"], start_ns=now, budget=content_hash(b),
                probe=PROBE_RESULT, with_g=b["with_g"], seconds=b["seconds"],
                recipes={j.tag: j.description() for j in jobs(b["with_g"])})


def registration(root, commit):
    record = read(root/"registration.json")
    expected = make_registration(root, commit, record["start_ns"])
    initial_keys = {j.key for j in jobs(expected["with_g"])}
    require(set(record["initial"]) == initial_keys and all(hex64(x) for x in record["initial"].values())
            and record == dict(expected, initial=record["initial"]), "训练登记错误")
    return record


def valid_trajectory(root, job, commit, reg, streams):
    row = read_row(root, job, commit)
    require(row["registration"] == content_hash(reg) and row["versions"] == reg["versions"]
            and row["inner_split"] == SPLIT and row["card"] == (job.seed-1) % 2
            and hex64(row["last_sha256"]) and hex64(row["weights_sha256"])
            and row["init"] == reg["initial"][job.key] and len(row["windows"]) == 1
            and row["windows"][0][0] == row["card"] and row["windows"][0][1] >= reg["start_ns"]
            and len(row["shuffle"]) == row["epochs"], job.key+" 训练来源不符")
    for i, value in enumerate(row["shuffle"]):
        require(hex64(value) and streams.setdefault((job.seed, i), value) == value,
                "编号的打乱顺序不符")
    return row


def freeze(root, commit, *, reconstruct=False):
    reg = registration(root, commit)
    if reconstruct:
        require(reg["initial"] == initial(reg["with_g"]), "无法逐位重建初值")
    group = jobs(reg["with_g"])
    expected = 120 if reg["with_g"] else 112
    require(len(group) == len({j.key for j in group}) == expected, "模型重复或遗漏")
    names = list(TOP)
    for sub in ("training", "reload"):
        names.extend(directory(root, sub, group))
    streams, weights, last = {}, set(), {}
    for job in group:
        row = valid_trajectory(root, job, commit, reg, streams)
        obj = read(root/"reload"/(job.key+".json"))
        require(type(obj["train"]) is int and 0 <= obj["train"] <= 35000
                and obj == dict(key=job.key, training=content_hash(row), weights=row["weights_sha256"],
                                epoch=row["selected_epoch"], val=validation_count(row["val_score"]),
                                train=obj["train"], card=row["card"]), "重载不符")
        weights.add(row["weights_sha256"])
        _, begin, end = row["windows"][0]
        require(last.get(job.seed, 0) < begin < end, "同编号训练次序不符")
        last[job.seed] = end
    require(len(weights) == len(group), "出现相同权重文件")
    return dict(commit=commit, files={n: lf(root/n) for n in names}, count=len(group),
                train_end_ns=max(last.values()), probe=PROBE_RESULT)


def verified(root, commit):
    frozen = read(root/"frozen.json")
    actual = freeze(root, commit)
    require(frozen["frozen_ns"] > actual["train_end_ns"]
            and frozen == dict(actual, frozen_ns=frozen["frozen_ns"]), "冻结与记录不符")
    return frozen


def finish(root, commit):
    frozen = verified(root, commit)
    group = jobs(registration(root, commit)["with_g"])
    mark = read(root/"release.json")
    require(mark == dict(frozen=content_hash(frozen), commit=commit, start_ns=mark["start_ns"])
            and mark["start_ns"] > frozen["frozen_ns"], "解封登记不符")
    files = dict(frozen["files"])
    for name in (["frozen.json", "release.json"] + directory(root, "opened", group)
                 + directory(root, "holdout", group)):
        files[name] = lf(root/name)
    last = [mark["start_ns"]]*2
    for job in group:
        row = read_row(root, job, commit)
        start = read(root/"opened"/(job.key+".json"))
        held = read(root/"holdout"/(job.key+".json"))
        card = row["card"]
        require(start == dict(key=job.key, frozen=content_hash(frozen), training=content_hash(row),
                              weights=row["weights_sha256"], epoch=row["selected_epoch"],
                              card=card, start_ns=start["start_ns"])
                and held == dict(**start, correct=held["correct"], bitmap=held["bitmap"],
                                 done_ns=held["done_ns"])
                and last[card] < start["start_ns"] < held["done_ns"] and type(held["correct"]) is int
                and int(unpack_bits(held["bitmap"]).sum()) == held["correct"], "留出次序、回执或位图错误")
        last[card] = held["done_ns"]
    return dict(commit=commit, files=files, count=len(group), done_ns=max(last), probe=PROBE_RESULT)
