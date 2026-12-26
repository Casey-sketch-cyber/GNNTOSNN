"""04j 中断证据与续接轨迹的共同校验。这里只读 JSON，不接触留出图或断点。"""
from pathlib import Path
import re

from direct_export import read
from gin_dose import Dose
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash

ORIGINAL = "ee747cc7a5c67c7126363877c3202624e1623277"
LOCK = "56e341231cfc3c64094efd6b0cbdcd9650c492b0"
PLAN = Path("tasks/04j-recovery.md")
PLAN_SHA = "36021ecf2151f1b5cf91ad2a5ef07fbf731c0b03c46069938c46c499d9493575"
WITNESS = Path("tasks/04j-interruption.json")
WITNESS_SHA = "f8bf6fb356f7770a6cf4b7f20139fa35905976f2a769038d99b71de9bd9c4a37"
OUTPUT = "gnntosnn-04j-recovery"
JOBS = tuple(Dose("gcn", "s", 4, 0, 10, s) for s in (911, 915, 917))
LANES = (0, 2, 3)
KEYS = {j.key for j in JOBS}


def witness():
    require(lf(PLAN) == PLAN_SHA and lf(WITNESS) == WITNESS_SHA, "事故锁稿改变")
    data = read(WITNESS)
    require(set(data["last"]) == KEYS, "续接白名单不符")
    return data


def incident(commit, start):
    anchor = witness()
    require(re.fullmatch("[0-9a-f]{40}", commit) and commit != ORIGINAL
            and type(start) is int and start > int(anchor["exit_ns"]), "续接来源或时钟不符")
    return dict(original_commit=ORIGINAL, recovery_commit=commit, start_ns=start,
                plan=PLAN_SHA, plan_commit=LOCK, evidence=WITNESS_SHA, anchor=anchor)


def binding(root, expected=None):
    """下游预检只读事故元数据，不取确认成绩或轨迹。"""
    row = read(root/"incident.json")
    require(row == incident(row["recovery_commit"], row["start_ns"])
            and (expected is None or row["recovery_commit"] == expected)
            and not (root/"failed").exists(), "事故凭据不一致")
    return dict(recovery_commit=row["recovery_commit"], incident=lf(root/"incident.json"))


def group(hashes):
    return [len(hashes), content_hash(hashes)]


def originals(files):
    """只用冻结清单中的指纹重算未续接的 151 份、93 份和六项登记。"""
    ref = witness()
    parts = {"top": {}, "train": {}, "reload": {}}
    for name, digest in files.items():
        path = Path(name)
        if name == "incident.json" or path.stem in KEYS:
            continue
        section = {"training": "train", "reload": "reload", ".": "top"}[path.parent.as_posix()]
        parts[section][name] = digest
    require(all(group(values) == ref[key] for key, values in parts.items()), "原有登记改变")


def prefix(history, shuffle, windows):
    return content_hash(dict(history=history, shuffle=shuffle, windows=windows))


def receipt(state, stamp, job):
    return dict(recovery_commit=stamp["recovery_commit"], original_commit=ORIGINAL,
                pre_resume_last_sha256=stamp["anchor"]["last"][job.key],
                prefix=prefix(state["history"], state["shuffle"], state["windows"]),
                epochs=len(state["history"]), done=state["done"], peak=state["peak"],
                elapsed=state["elapsed"])


def check_row(row, stamp):
    """原单窗不变。原轮末已达终态时只收尾，否则恰好再加一个训练窗口。"""
    key, windows = row["key"], row["windows"]
    if stamp is None or key not in KEYS:
        require(len(windows) == 1 and "recovery" not in row, "未经授权的续接")
        return
    info = row["recovery"]
    n, done = info["epochs"], info["done"]
    require(type(n) is int and n > 0 and type(done) is bool and row["card"] == 0
            and row["commit"] == info["original_commit"] == ORIGINAL
            and stamp["recovery_commit"] == info["recovery_commit"]
            and info["pre_resume_last_sha256"] == stamp["anchor"]["last"][key]
            and windows[0][0] == 0 and windows[0][2] <= int(stamp["anchor"]["failed_ns"])
            and info["prefix"] == prefix(row["history"][:n], row["shuffle"][:n], windows[:1]),
            "断点来源或原轨迹错误")
    if done:
        require(len(windows) == 1 and n == row["epochs"]
                and row["last_sha256"] == info["pre_resume_last_sha256"]
                and row["elapsed_seconds"] == info["elapsed"] and row["peak_bytes"] == info["peak"],
                "终态被重复训练")
    else:
        require(len(windows) == 2 and n < row["epochs"] and windows[1][0] == 0
                and windows[0][2] < stamp["start_ns"] <= windows[1][1] < windows[1][2]
                and row["elapsed_seconds"] > info["elapsed"] and row["peak_bytes"] >= info["peak"],
                "续接窗口或计时错误")
