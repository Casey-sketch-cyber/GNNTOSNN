"""原故障现场只读，唯一例外是由单独评测入口解锁的原 H。"""
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import time

import torch

import direct_guard as guard
import gin_dose_audit as audit
from direct_export import read
from gin_dose import base_jobs, confirm_jobs, for_card, screen_jobs
from gin_learn import check_checkpoint, folders, read_row
from gin_noise import require
from gin_recovery import JOBS, KEYS, LANES, ORIGINAL, binding, group, receipt, witness
from gin_recovery_train import equal
from gnn2snn.teachers.state import sha256


def own(f):
    require(f.resolve(strict=True) == f and f.is_file() and f.stat().st_uid == os.getuid(),
            "路径或属主不符")
    return f


def device_check(anchor, registration_ns):
    cards = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,name,driver_version", "--format=csv,noheader"])
    require(hashlib.sha256(cards).hexdigest() == anchor["cards"]
            and sha256(Path("/proc/sys/kernel/random/boot_id")) == anchor["boot"]
            and time.time_ns()-int(time.clock_gettime(time.CLOCK_BOOTTIME)*1e9) < registration_ns,
            "硬件、驱动或系统启动改变")


def snapshot(old, opened=False):
    """核对失败、旧部署和所有旧件。H 在冻结前只做 stat 检查。"""
    anchor = witness()
    require(not any(old.rglob("*.pending")) and not any((old/name).exists() for name in
            ("opened", "holdout", "frozen.json", "seal.json", "control/opened.json")),
            "原现场出现新动作")
    failed = own(old/"failed")
    require(sha256(failed) == anchor["failed"] and str(failed.stat().st_mtime_ns) == anchor["failed_ns"]
            and 10**9 < failed.stat().st_mtime_ns -
            (old/"reload/gcn-s-l4w0-p10-s913.json").stat().st_mtime_ns < 2*10**9, "故障时间不符")
    deploy = Path.home()/"code"/("gnntosnn-04j-"+ORIGINAL[:12])
    for k, name in (("profile_log", "profile.log"), ("profile_exit", "profile.exit"),
                    ("script", "train.sh"), ("log", "train.log"), ("exit", "train.exit")):
        require(sha256(own(deploy/("g4j_"+name))) == anchor[k], "原启动或退出凭据变化")
    done = deploy/"g4j_train.exit"
    require(done.read_text().strip() == "1" and str(done.stat().st_mtime_ns) == anchor["exit_ns"]
            and (deploy/"g4j_profile.exit").read_text().strip() == "0", "旧退出不符")
    reg = audit.registration(old, ORIGINAL)
    device_check(anchor, reg["start_ns"])
    data = reg["data"]["splits"]
    for key in ("T", "V"):
        require(sha256(own(old/"data"/(key+".pt"))) == data[key]["file"], "原开发图变化")
    h = own(old/"data/H.pt")
    require(h.stat().st_nlink == 1 and (h.stat().st_mode & 0o777) == (0o400 if opened else 0),
            "H 权限或链接不符")
    if opened:
        require(sha256(h) == data["H"]["file"], "留出文件变化")
    else:
        require(str(h.stat().st_ctime_ns) == anchor["hold_change_ns"], "提前操作留出")
    selection = audit.after_screen(old, ORIGINAL)
    require(selection == read(old/"panel.json"), "筛选表不符")
    chosen = selection["chosen"]
    confirm = confirm_jobs(chosen)
    jobs = base_jobs()+screen_jobs(chosen["gcn"])+confirm
    lanes = [j for j in for_card(confirm, 0) if j.family == "gcn" and j.steps]
    require(audit.budget(old, ORIGINAL)["cards"]["0"]["gcn-s"]["lanes"] == 4
            and tuple(lanes[i::4][-1] for i in LANES) == JOBS
            and len(jobs) == 154 and len(confirm) == 96, "原分道或任务数变化")
    complete = {j.key for j in jobs}-KEYS
    fixed = {"top": [old/(name+".json") for name in audit.TOP],
             "train": list((old/"training").iterdir()), "reload": list((old/"reload").iterdir()),
             "control": list((old/"control").iterdir()),
             "model": [x for x in (old/"models").glob("*/*") if x.parent.name not in KEYS]}
    require({x.name for x in (old/"models").iterdir()} == complete | KEYS
            and {p.stem for p in fixed["train"]} == complete
            and {p.stem for p in fixed["reload"]} == {j.key for j in confirm}-KEYS, "旧件有缺漏")
    files = {}
    for tag, paths in fixed.items():
        entries = {p.relative_to(old).as_posix(): sha256(own(p)) for p in paths}
        require(group(entries) == anchor[tag], "旧件集合摘要异常")
        if tag != "control":
            files.update(entries)
    for job in JOBS:
        folder, _ = folders(old, job)
        last = own(folder/"last.pt")
        require(set(folder.iterdir()) == {last} and last.stat().st_mtime_ns <= failed.stat().st_mtime_ns
                and sha256(last) == anchor["last"][job.key], "旧断点异常")
        files[last.relative_to(old).as_posix()] = anchor["last"][job.key]
    return reg, files


def stage(old, root, files):
    require(len(files) == 6+151+93+302+3, "原对象数量错误")
    for name, sig in files.items():
        target = root/name
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        with own(old/name).open("rb") as source, target.open("xb") as out:
            shutil.copyfileobj(source, out)
            out.flush()
            os.fsync(out.fileno())
        require(sha256(own(target)) == sig, "副本字节不符")
    guard.sync_dir(root)


def verify_copies(old, root, commit, opened=False):
    reg, files = snapshot(old, opened)
    binding(root, commit)
    stamp = read(root/"incident.json")
    for name, sig in files.items():
        if Path(name).parent.name not in KEYS:
            require(sha256(own(root/name)) == sig, "已完成对象发生改变")
    for job in JOBS:
        before = torch.load(folders(old, job)[0]/"last.pt", map_location="cpu", weights_only=True)
        row = read_row(root, job, ORIGINAL)
        folder, _ = folders(root, job)
        after = torch.load(own(folder/"last.pt"), map_location="cpu", weights_only=True)
        n = len(before["history"])
        require(row["recovery"] == receipt(before, stamp, job)
                and after["meta"] == before["meta"] and after["history"][:n] == before["history"]
                and after["shuffle"][:n] == before["shuffle"] and after["windows"][:1] == before["windows"]
                and (after["selected_epoch"] > n or equal(after["best"], before["best"])),
                "原训练前缀或最佳状态变动")
        check_checkpoint(folder, row)
    return reg
