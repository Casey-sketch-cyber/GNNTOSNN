"""人工暂停后的单次续跑。原检出训练，独立检出验证现场并恢复调度。"""
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch

import author_pause_check as prior
from authorgin import access, fitting, gate, race, recipes
from countgin.base import check, digest, load_json, need, record, stamp
from countgin.isolation import metadata
from countgin.schedule import check_gpu, schedule

CHECKOUT = prior.HERE
ORIGINAL = fitting.trial
SHORT = None  # 仅独立合成测试在自己的进程内替换。
ARCHIVE = "fit-paused-1"
STAGE = "fit-staging-1"
TRACK = "fit-resume-1"


def syncdir(p):
    fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def swap_name(source, target):
    """同一父目录内更名。目标即使为空也不覆盖。"""
    need(source.parent == target.parent and source.resolve() == source
         and not source.is_symlink(), "换名范围")
    rename = ctypes.CDLL(None, use_errno=True).renameat2
    rename.argtypes = [ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_uint]
    rename.restype = ctypes.c_int
    fd = os.open(source.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        if rename(fd, os.fsencode(source.name), fd, os.fsencode(target.name), 1) != 0:
            code = ctypes.get_errno()
            raise OSError(code, os.strerror(code))
        os.fsync(fd)
    finally:
        os.close(fd)


def replicate(src, dest):
    if src.is_dir():
        prior.directory(src)
        dest.mkdir(mode=0o700)
        for p in sorted(src.iterdir()):
            replicate(p, dest/p.name)
        syncdir(dest)
    else:
        mode = metadata(src)[-1]
        need(mode in (0o400, 0o600) and src.resolve() == src, "复制来源")
        with src.open("rb") as f, dest.open("xb") as out:
            shutil.copyfileobj(f, out)
            out.flush()
            os.fchmod(out.fileno(), mode)
            os.fsync(out.fileno())
        need(metadata(dest)[-1] == mode and digest(dest) == digest(src), "复制不一致")


def controller():
    version, old = prior.checked()
    name = "tasks/05c-resume-approved.json"
    spec = load_json(CHECKOUT/name)
    need(Path(__file__).resolve() == CHECKOUT/"scripts/author_resume.py" and
         spec["version"] == prior.git("rev-parse", "HEAD^") and
         spec["approved"] == old["approved"] and spec["protocol"] == gate.PROTOCOL and
         spec["stage"] == "resume" and spec["trainer"] == prior.TRAINER and
         spec["lock"] == prior.LOCK and spec["first"] == prior.FIRST and
         spec["partition"] == access.SPLIT_SHA and spec["checker"] == old["checker"] and
         prior.git("diff", "--name-only", spec["version"], version) == name, "恢复许可")
    for key, files in (("inspected", ("scripts/author_pause_check.py",)),
                       ("tested", ("scripts/author_pause_check.py", "scripts/author_resume.py",
                                    "scripts/author_resume_test.py"))):
        prior.git("merge-base", "--is-ancestor", spec[key], version)
        need(not prior.git("diff", "--name-only", spec[key], version, "--", *files), "核准树差异")
    home = access.home()
    need(SHORT is None and fitting.trial is ORIGINAL, "实训路径")
    one = load_json(home/"reports"/("pause-check-"+spec["inspected"][:10]+".json"), spec["check"])
    two = load_json(home/"reports"/("resume-test-"+spec["tested"][:10]+".json"), spec["test"])
    need(one["controller"] == spec["inspected"] and one["program"] == digest(prior.__file__)
         and one["verified"] is True and one["trainer"] == prior.TRAINER and
         two["controller"] == spec["tested"] and two["trainer"] == prior.TRAINER
         and two["verified"] is True and two["synthetic"] is True and
         two["program"] == digest(__file__) and two["check"] == one["program"], "验收来源")
    return version, old, spec, one["checked"]


def remaining():
    jobs = {u: r for u, r in race.order().items() if u not in prior.COMPLETE}
    need(len(jobs) == 132 and set(prior.PREFIX) <= set(jobs), "剩余单元")
    return jobs


def prepare(home, evidence, ticket):
    run, saved = home/"fit", home/ARCHIVE
    temp, trace = home/STAGE, home/TRACK
    need(not any(os.path.lexists(p) for p in (saved, temp, trace, home/"reports/fitted.json")),
         "目标已存在")
    before = prior.inventory(run)
    need(prior.fingerprint(before) == evidence["tree"], "恢复前清单")
    trace.mkdir(mode=0o700)
    ticket_hash = record(trace/"start.json", ticket)
    temp.mkdir(mode=0o700)
    (trace/"prefix").mkdir(mode=0o700)
    (trace/"claims").mkdir(mode=0o700)
    keep = ["started.json"]+[p for u in prior.COMPLETE for p in prior.unit_files(u)]
    for name in keep:
        replicate(run/name, temp/name)
    for u in prior.PREFIX:
        replicate(run/u, trace/"prefix"/u)
    syncdir(temp)
    syncdir(trace/"prefix")
    need(prior.inventory(temp) == {n: before[n] for n in keep} and
         prior.inventory(trace/"prefix") == {u: before[u] for u in prior.PREFIX},
         "准备区不一致")
    need(prior.inventory(run) == before, "原目录变化")
    syncdir(home)
    for i, (src, dst) in enumerate(((run, saved), (temp, run))):
        for step in ("before", "after"):
            if step == "after":
                swap_name(src, dst)
            record(trace/f"switch-{i}-{step}.json",
                   dict(source=src.name, target=dst.name, event=step, time=stamp()))
            syncdir(trace)
    need(prior.inventory(saved) == before and prior.inventory(run) == {n: before[n] for n in keep},
         "更名校验")
    return ticket_hash


def check_reused(old, new):
    a, b = prior.inventory(old), prior.inventory(new)
    need(all(b.get(k) == v for k, v in a.items()), "前缀文件未逐字节保留")


class Prefix:
    """在原 fit() 的顺序中只复用已完整写入的前缀，其后透传。"""

    def __init__(self, folder, u, approved, count):
        self.u = u
        self.key, _, self.family, _ = race.order()[u]
        self.count, self.index = count, 0
        self.dest = folder/u
        self.backup = folder.parent/TRACK/"prefix"/u
        need(approved == prior.fingerprint(prior.inventory(self.backup))
             and self.count == prior.PREFIX[u], "备份来源")
        self.used = set()
        self.prefix = []

    def __call__(self, cls, key, cfg, seed, source, checkpoints, version, stop, short=None):
        need(checkpoints == self.dest and version == prior.TRAINER and not stop.exists()
             and key == self.key and cfg.model == self.family and short == SHORT, "续跑请求")
        idx = self.index
        self.index += 1
        if idx >= self.count:
            if idx == self.count:
                need(len(self.used) == self.count, "前缀未耗尽")
                check_reused(self.backup, self.dest)
            return ORIGINAL(cls, key, cfg, seed, source, checkpoints, version, stop, short)
        need(prior.prefix_steps(self.family, self.prefix)[idx] == (cfg.cell, seed), "前缀顺序")
        filename = f"{cfg.model}-{cfg.cell}-{seed}.pt"
        note = self.backup/(filename+".json")
        need(note.is_file() and filename not in self.used, "复用顺序")
        row = load_json(note)
        train, _, _, average = source
        need(row["file"] == filename and (row["method"], row["cell"], row["seed"]) ==
             (cfg.model, cfg.cell, seed) and cfg == recipes.recipe(self.family, cfg.cell)
             and row["avg"] == average, "前缀参数或训练平均度不符")
        prior.check_replay(cls, key, cfg, row, train.count, train.device)
        replicate(self.backup/filename, checkpoints/filename)
        fitting.reload(cls, checkpoints/filename, row, version, key, train.device)
        self.used.add(filename)
        self.prefix.append(dict(row))
        history = row.pop("history")
        return row, history


def run_unit(home, u, ticket, ticket_hash):
    run = home/"fit"
    note = home/TRACK/"claims"/(u+".json")
    n = prior.PREFIX.get(u, 0)
    need(u in remaining() and fitting.trial is ORIGINAL and not (run/"STOP").exists(),
         "续跑工作单元")
    record(note, dict(unit=u, ticket=ticket_hash, time=stamp(), resumed=n))
    if not n:
        race.worker(str(run), u)
        return
    token = ticket["prefix"][u]
    saved = Prefix(run, u, token, n)
    with patch.object(fitting, "trial", saved):
        race.worker(str(run), u)
    need(saved.index > n and len(saved.used) == n and fitting.trial is ORIGINAL, "复用数量")
    check_reused(saved.backup, saved.dest)


def dispatch(folder, u):
    version, _, spec, info = controller()
    home = access.home()
    need(str(home/"fit") == folder, "非本次运行目录")
    token = os.environ["RESUME_TICKET"]
    ticket = load_json(home/TRACK/"start.json", token)
    need(ticket["commit"] == version and ticket["trainer"] == prior.TRAINER
         and ticket["check"] == spec["check"] and ticket["test"] == spec["test"]
         and ticket["prefix"] == {k: v["evidence"] for k, v in info["partial"].items()}
         and ticket["remaining"] == list(remaining()), "子进程许可")
    run_unit(home, u, ticket, token)


def restored(home, evidence, token):
    run, archive, trace = home/"fit", home/ARCHIVE, home/TRACK
    need(not os.path.lexists(run/"STOP") and not os.path.lexists(home/STAGE), "再次中断")
    old, new = prior.inventory(archive), prior.inventory(run)
    times = {str(p.relative_to(archive)): p.stat().st_mtime_ns for p in archive.rglob('*') if p.is_file()}
    need(prior.fingerprint(times) == evidence['times'], '原暂停文件时间变化')
    need(prior.fingerprint(old) == evidence["tree"] and old["started.json"] == new["started.json"],
         "原现场或启动记录变化")
    need(set(new) == {"started.json"}.union(*(prior.unit_files(u) for u in race.order())),
         "拟合成品或认领缺失")
    for u in prior.COMPLETE:
        need(all(new[n] == old[n] for n in prior.unit_files(u)), "完整单元变化")
    for u in prior.PREFIX:
        check_reused(archive/u, run/u)
        need(prior.inventory(trace/"prefix"/u) == old[u], "备份变化")
    claims = trace/"claims"
    need({p.name for p in claims.iterdir()} == {u+".json" for u in remaining()}, "续跑认领清单")
    for u in remaining():
        note = load_json(claims/(u+".json"))
        need(note["unit"] == u and note["ticket"] == token and
             note["resumed"] == prior.PREFIX.get(u, 0), "续跑认领绑定")
    return dict(archive=ARCHIVE, inventory=evidence["tree"], preserved_count=len(prior.COMPLETE),
                prefixes=len(prior.PREFIX), reused=sum(prior.PREFIX.values()), jobs=len(remaining()),
                claims=prior.fingerprint(prior.inventory(claims)), verified=True)


def all_inputs(home):
    access.kernel_path()
    for key, rec in access.partition()["datasets"].items():
        for fold in range(10):
            for role in "TV":
                name = f"{role}{fold}.npz"
                path = check(home/"organize"/key/name, rec["files"][name])
                need(metadata(path)[-1] == 0o400, "输入权限")


def new_ticket(version, provenance, proof, devices, details):
    return dict(commit=version, trainer=prior.TRAINER, lock=prior.LOCK,
                program=digest(__file__), first=prior.FIRST, started=stamp(),
                check=provenance["check"], test=provenance["test"],
                prefix={u: v["evidence"] for u, v in proof["partial"].items()},
                remaining=list(remaining()), preserved=list(prior.COMPLETE),
                devices=devices, runtime=details)


def finalize(home, start, ticket, token, proof):
    run, trace = home/"fit", home/TRACK
    meta = race.collect(run, prior.TRAINER)
    evidence = restored(home, proof, token)
    need(load_json(trace/"start.json", token) == ticket and
         load_json(run/"started.json", prior.FIRST) == start and
         access.secure("HY") == start["sealed"], "续跑回执或封存变化")
    result = dict(**ticket, **evidence, ticket=token, finished=stamp(), sealed=40)
    name = "resume-"+ticket["commit"][:10]+".json"
    summary = record(home/"reports"/name, result)
    print(name, summary, flush=True)
    output = dict(**start, closed=stamp(), first=prior.FIRST, **meta,
                  resume=dict(**result, receipt=summary))
    print(record(home/"reports/fitted.json", output), flush=True)


def main():
    version, old, spec, proof = controller()
    home = access.home()
    access.worker_device(None)
    start = prior.start_checks(home, old, home/"fit")
    need(not os.path.lexists(home/"reports"/("resume-"+version[:10]+".json")), "已有恢复回执")
    check_gpu()
    all_inputs(home)
    need(shutil.disk_usage(home).free > 10 * (1 << 30), "磁盘余量低")
    cls, _ = gate.official()
    measured = prior.snapshot(home/"fit", cls, access.partition(), prior.FIRST,
                              prior.STOP, home/"logs/bfit.end")
    need(measured == proof and spec["first"] == prior.FIRST and
         access.secure("HY") == start["sealed"], "清点证据变化")
    details = subprocess.check_output(["nvidia-smi", "--query-gpu=index,name,driver_version",
                                       "--format=csv,noheader"], text=True).splitlines()
    devices = check_gpu()
    ticket = new_ticket(version, spec, proof, devices, details)
    token = prepare(home, proof, ticket)
    os.environ["RESUME_TICKET"] = token
    schedule("fit", home/"fit", "author_resume", home/"fit", remaining())
    need(controller()[0] == version, "恢复检出变化")
    finalize(home, start, ticket, token, proof)


if __name__ == "__main__":
    try:
        if len(sys.argv) == 1:
            main()
        else:
            dispatch(*sys.argv[1:])
    except Exception as exc:
        import traceback
        print("resume stopped", type(exc).__name__,
              [(f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)], flush=True)
        raise SystemExit(1) from None
