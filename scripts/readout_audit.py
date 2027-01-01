"""04o 锁定筛选与确认，将执行清单和逻辑组名分开。"""
from pathlib import Path

from direct_export import read
from gin_dose_audit import directory, hex64
from gin_learn import read_row
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash, validation_count
from readout_budget import estimate
from readout_data import OLD_REG, OLD_SHA, SPLIT, sources
from readout_model import (LOCK, PLANS, choose, confirm, initial, panel, screen, waves)

TOP = ("profile0.json", "profile1.json", "budget.json", "data.json", "screen.json")


def budget(root, commit):
    records = [read(root/f"profile{card}.json") for card in (0, 1)]
    require(all(rec["commit"] == commit and rec["card"] == card and rec["plans"] == PLANS
                and rec["start_ns"] < rec["end_ns"] for card, rec in enumerate(records)),
            "预检提交或设备不符")
    return dict(commit=commit, profiles=[content_hash(x) for x in records], **estimate(records))


def inputs(root):
    require(all(lf(Path(name)) == sha for name, sha in PLANS.items()), "任务书变化")
    f, v = sources()
    data = read(root/"data.json")
    r, w = [data["splits"][k] for k in ("R", "W")]
    require(data == dict(seed=SPLIT, previous=OLD_SHA, source=f["file"],
                         splits=dict(R=r, W=w, V=v)) and r["count"] == 30000 and w["count"] == 5000
            and all(r[k]+w[k] == f[k] for k in ("nodes", "edges"))
            and all(hex64(part[k]) and r[k] != w[k] for k in ("file", "input", "indices")
                    for part in (r, w)), "数据登记变化")
    return data


def make_registration(root, commit, phase, now):
    require(phase in ("screen", "confirm"), "训练阶段错误")
    b = budget(root, commit)
    require(b == read(root/"budget.json") and b["feasible"] and all(
        read(root/f"profile{card}.json")["end_ns"] < now for card in (0, 1)), "预算错误")
    fingerprint = None
    if phase == "screen":
        group = screen()
    else:
        selection = verified_screen(root, commit)
        require(selection["frozen_ns"] < now, "确认早于筛选封存")
        fingerprint = content_hash(selection)
        group = confirm(selection["chosen"], b["extra"])
    spec = dict(commit=commit, phase=phase, plans=PLANS, lock=LOCK, versions=read(OLD_REG)["versions"],
                data=inputs(root), start_ns=now, budget=content_hash(b), extra=b["extra"],
                seconds=b["seconds"], selection=fingerprint, jobs=[j.key for j in group])
    return group, spec


def registration(root, commit, phase, reconstruct=False):
    record = read(root/(phase+".json"))
    group, spec = make_registration(root, commit, phase, record["start_ns"])
    hashes = record["initial"]
    require(set(hashes) == {j.key for j in group} and all(hex64(x) for x in hashes.values())
            and record == dict(spec, initial=hashes), "训练登记错误")
    if reconstruct:
        require(hashes == initial(group), "初始权重重建不符")
    return group, record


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


def validate_set(root, group, reg):
    starts, ends, weights, counts, streams = {}, {}, set(), {}, {}
    for job in group:
        row = valid_trajectory(root, job, reg["commit"], reg, streams)
        obj = read(root/"reload"/(job.key+".json"))
        require(type(obj["train"]) is int and 0 <= obj["train"] <= 30000
                and obj == dict(key=job.key, training=content_hash(row), weights=row["weights_sha256"],
                                epoch=row["selected_epoch"], val=validation_count(row["val_score"]),
                                train=obj["train"], card=row["card"]), "重载不符")
        counts[job.key] = obj["val"]
        weights.add(row["weights_sha256"])
        _, starts[job.key], ends[job.key] = row["windows"][0]
        require(starts[job.key] < ends[job.key], "训练窗口异常")
    require(len(weights) == len(group) == len(counts), "权重相同或任务重复")
    for card in (0, 1):
        prev = reg["start_ns"]
        for wave in waves(group, card):
            require(prev < min(starts[j.key] for j in wave), "同卡波次交错")
            prev = max(ends[j.key] for j in wave)
    return counts, max(ends.values())


def files(root, jobs, *, exact):
    names = list(TOP)
    for sub in ("training", "reload"):
        names.extend(directory(root, sub, jobs) if exact else
                     [f"{sub}/{j.key}.json" for j in jobs])
    return {n: lf(root/n) for n in names}


def freeze_screen(root, commit, *, reconstruct=False):
    group, reg = registration(root, commit, "screen", reconstruct)
    counts, end = validate_set(root, group, reg)
    selected = choose(counts)
    logical = panel(selected, reg["extra"])
    return dict(commit=commit, files=files(root, group, exact=reconstruct),
                train_end_ns=end, count=len(group), counts=counts, chosen=selected,
                aliases={k: [j.key for j in v] for k, v in logical.items()})


def verified_screen(root, commit):
    selection = read(root/"selected.json")
    actual = freeze_screen(root, commit)
    require(selection["frozen_ns"] > actual["train_end_ns"] and
            selection == dict(actual, frozen_ns=selection["frozen_ns"]), "筛选封存不符")
    return selection


def freeze(root, commit, *, reconstruct=False):
    group, reg = registration(root, commit, "confirm", reconstruct)
    _, end = validate_set(root, group, reg)
    names = files(root, screen()+group, exact=True)
    names.update({name: lf(root/name) for name in ("selected.json", "confirm.json")})
    return dict(commit=commit, files=names, train_end_ns=end, count=len(group),
                screen_count=len(screen()), extra=reg["extra"])


def verified(root, commit):
    frozen = read(root/"frozen.json")
    actual = freeze(root, commit)
    require(frozen["frozen_ns"] > actual["train_end_ns"]
            and frozen == dict(actual, frozen_ns=frozen["frozen_ns"]), "确认封存不符")
    return frozen
