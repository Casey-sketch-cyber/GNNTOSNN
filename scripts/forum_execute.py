"""05a 一次阶段控制。只有本模块的源检查、解封和评分入口接触私有源区。"""
import argparse
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

import numpy as np

from forum_archive import LOCK, private_source, read, require, save, sha, version
from forum_metrics import score_all
from forum_runs import (audit_fits, audit_predictions, authorize_fit, check_quiet, freeze, get_reg, phase_lanes,
                        run_lane, seal_predictions, select, versions)
from forum_specs import GRID, SPLITS, digest, load_train, unpack, check_tensor, trials

DATA_COMMIT = "d755cb67bc7dc51300d461183a3f4e432bd0a65c"
SCRIPTS = ("archive", "source", "tree", "features", "prepare", "verify_prefix", "missing", "metrics",
           "nets", "specs", "fit", "runs", "execute")


def source_gate(base, proof, *, after_input=False):
    require(base.is_dir() and base == base.resolve(strict=True) and
            base.name == proof["prefix"], "非登记路径")
    require(sha(base/"manifest.json") == proof["manifest"]
            and sha(base/"verified.json") == proof["verified"], "准备或样本复核记录不符")
    manifest, verified = read(base/"manifest.json"), read(base/"verified.json")
    require(manifest["commit"] == verified["commit"] == DATA_COMMIT and manifest["plan"] == LOCK and
            verified["n"] == 256 and not verified["mismatches"] and
            verified["max_float32_difference"] < 1.e-5 and verified["manifest"] == proof["manifest"]
            and manifest["coverage_sha256"] == proof["coverage"] and
            sha(base/"train-source.json") == proof["source"], "训练输入来源审批不符")
    require(all((base/p).stat().st_mode & 0o777 == 0 and not (base/p).is_symlink()
                for p in ("H-input.npz", "H-local.npz")), "留出未处于封存状态")
    for name in ("H-local.npz",) if after_input else ("H-input.npz", "H-local.npz"):
        require((base/name).stat().st_ctime_ns == int(proof["closed_ns"][name]), "封存变更时间不符")
    require(verified["rechecked"]["n_affected"] == 18 and verified["rechecked"]["n_missing"] == 79
            and all(verified["rechecked"]["conflicts"][s] == manifest["missing_and_clock"][s]["conflicts"]
                    for s in ("T", "V", "H")), "未完成缺根独立核查")
    for key in ("T", "V", "H"):
        errors = sum(manifest["exclusions"][key].get(k, 0) for k in
                     ("invalid_parent", "wrong_depth", "missing_or_late_root"))
        require(20*errors <= errors+manifest["splits"][key]["eligible"], "结构异常比例不符")
    return manifest


def stage(root, commit, approval, ap_sha, cards, base):
    require(root.parent.stat().st_mode & 0o077 == 0 and not root.exists() and
            sha(approval) == ap_sha, "执行目录已占用或审批指纹不符")
    proof = read(approval)
    require(proof["commit"] == commit and proof["data_commit"] == DATA_COMMIT and
            proof["approved"] == ["Codex", "Claude", "Gemini"] and proof["protocol"] == LOCK and
            proof["versions"] == versions() and proof["grid"] == digest(GRID), "无效许可或版本")
    require(set(cards) == {"0", "1"} and len(set(cards.values())) == 2, "两张独立训练卡")
    manifest = source_gate(base, proof)
    root.mkdir(mode=0o700)
    for name in ("training", "models", "events", "outputs"):
        (root/name).mkdir(mode=0o700)
    target = root/"training"
    for name in SPLITS+("train-source.json",):
        src = base/name
        require(not src.is_symlink() and src.is_file(), "输入路径意外")
        shutil.copyfile(src, target/name)
        (target/name).chmod(0o400)
        expected = proof["source"] if name == "train-source.json" else manifest["files"][name]
        require(sha(target/name) == expected, "包传递指纹不符")
    target.chmod(0o500)
    train, val, _, primary = load_train(target, proof["source"])
    require(primary == manifest["primary"] and all(len(x["y"]) == manifest["splits"][s]["n"]
             for s, x in (("T", train), ("V", val))), "样本数不符")
    reg = dict(commit=commit, data_commit=DATA_COMMIT, approval=ap_sha, protocol=LOCK, cards=cards,
               primary=primary, versions=versions(), grid=digest(GRID), source=proof["source"],
               stats=manifest["files"]["stats.npz"], manifest=proof["manifest"],
               time_ns=time.time_ns())
    save(root/"registered.json", reg)


def closed_read(path, expected, action):
    """只在提前登记的阶段临时开放指定文件，异常时也恢复为 000。"""
    require(path.stat().st_mode & 0o777 == 0 and not path.is_symlink(), "封存状态异常")
    # 短暂开放期间只记信号，避免异常正好打断恢复权限的 finally。
    interrupted = []
    old = {}
    try:
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            old[sig] = signal.signal(sig, lambda signum, frame: interrupted.append(signum))
        try:
            path.chmod(0o400)
            require(sha(path) == expected, "留出来源不符")
            value = action(path)
        finally:
            path.chmod(0)
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)
    if interrupted:
        raise InterruptedError("读取时收到中止信号，已重封")
    return value


def release_input(root, commit, base, proof, expected_freeze):
    reg = get_reg(root, commit)
    require(not (root/"input.npz").exists() and not (root/"released.json").exists()
            and not (root/"input-opened.json").exists() and sha(root/"frozen.json") == expected_freeze,
            "输入已开放或登记变化")
    m = source_gate(base, proof)
    frozen = read(root/"frozen.json")
    files, _, choices = audit_fits(root, reg, True)
    require(frozen["files"] == files and frozen["registration"] == sha(root/"registered.json")
            and frozen["choice"] == sha(root/"chosen.json") and
            choices == read(root/"chosen.json")["models"] and len(frozen["entries"]) == 90 and
            frozen["entries"] == {t.key: files[t.key] for t in trials(choices)}, "训练记录或冻结情况变化")
    stamp = time.time_ns()
    require(stamp > frozen["time_ns"], "时序不符")
    save(root/"input-opened.json", dict(start=stamp, frozen=expected_freeze))
    dest = root/"input.npz"
    h = m["files"]["H-input.npz"]
    def copy_input(f):
        with dest.open("xb") as fp, f.open("rb") as src:
            shutil.copyfileobj(src, fp)
    closed_read(base/"H-input.npz", h, copy_input)
    dest.chmod(0o400)
    n = m["splits"]["H"]["n"]
    check_tensor(unpack(dest, h), n, False)
    save(root/"released.json", dict(commit=commit, freeze=expected_freeze, input=h, n=n,
                                    reclosed_ns=(base/"H-input.npz").stat().st_ctime_ns,
                                    opened=sha(root/"input-opened.json"), time_ns=time.time_ns()))


def score(root, commit, base, proof, expected_seal):
    reg = get_reg(root, commit)
    require(sha(root/"sealed.json") == expected_seal and not (root/"label-opened.json").exists()
            and not (root/"results.json").exists(), "已经计分或未按预设名单封存")
    manifest = source_gate(base, proof, after_input=True)
    files, predictions = audit_predictions(root, reg)
    sealed = read(root/"sealed.json")
    require(sealed["entries"] == files and sealed["release"] == sha(root/"released.json") and
            sealed["commit"] == commit and sealed["time_ns"] < time.time_ns(), "预测来源变化")
    require(read(root/"released.json")["reclosed_ns"] == (base/"H-input.npz").stat().st_ctime_ns,
            "匿名输入再次封存的时间改变")
    key = manifest["files"]["H-local.npz"]
    save(root/"label-opened.json", dict(time_ns=time.time_ns(), seal=expected_seal, outcome=key))
    local = closed_read(base/"H-local.npz", key, lambda p: unpack(p, key))
    require(set(local) == {"y", "weeks"} and local["y"].ndim == 1 and
            local["y"].shape == local["weeks"].shape and
            len(local["y"]) == read(root/"released.json")["n"], "留出规格变化")
    out, weekly = score_all(local["y"], local["weeks"], predictions, reg["primary"])
    save(root/"weekly.json", weekly)
    out.update(commit=commit, registration=sha(root/"registered.json"), seal=expected_seal,
               weekly=sha(root/"weekly.json"), opened=sha(root/"label-opened.json"),
               completed=time.time_ns())
    save(root/"results.json", out)


def cards_available():
    def query(fields):
        return subprocess.check_output(["nvidia-smi", fields, "--format=csv,noheader,nounits"],
                                       text=True).strip().splitlines()
    cards = {}
    require(not query("--query-compute-apps=pid"), "物理卡在使用，停止")
    for line in query("--query-gpu=index,name,uuid,memory.total,memory.used,utilization.gpu"):
        idx, name, uid, total, used, percent = [f.strip() for f in line.split(",")]
        require(idx in ("0", "1") and "RTX 6000D" in name and
                int(total) > 80000 and int(used) < 256 and int(percent) <= 2,
                "型号、用量或负载与预检要求不符")
        cards[idx] = uid
    require(set(cards) == {"0", "1"} and len(set(cards.values())) == 2, "卡号缺漏")
    return cards


def card_hashes(cards):
    return {k: digest(v.removeprefix("GPU-").lower()) for k, v in cards.items()}


def child_status(proc):
    """只观察不回收。直至组清理结束，进程号都仍由本次工作者占有。"""
    status = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
    if status is None:
        return None
    return status.si_status if status.si_code == os.CLD_EXITED else -status.si_status


def group_exists(pid):
    try:
        os.killpg(pid, 0)
    except ProcessLookupError:
        return False
    return True


def stop_owned(procs, timeout=8.):
    """仅处理本控制器用 start_new_session 创建且尚未回收的子进程组。"""
    def notify(sig):
        for proc in procs:
            try:
                if proc.returncode is None and os.getpgid(proc.pid) == proc.pid:
                    os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
    notify(signal.SIGTERM)
    end = time.monotonic()+timeout
    def active():
        if any(child_status(p) is None for p in procs):
            return True
        # 组长保留到最后，确保组号不会被复用。只查是否还有同组子进程。
        leaders = {p.pid for p in procs}
        if leaders:
            for entry in os.listdir("/proc"):
                if entry.isdigit() and int(entry) not in leaders:
                    try:
                        if os.getpgid(int(entry)) in leaders:
                            return True
                    except (ProcessLookupError, PermissionError):
                        pass
        return False
    while time.monotonic() < end and active():
        time.sleep(.05)
    if active():
        notify(signal.SIGKILL)
    for proc in procs:
        proc.wait(timeout=30)
    confirm_gone(procs)


def confirm_gone(procs):
    for _ in range(100):
        if not any(group_exists(p.pid) for p in procs):
            return
        time.sleep(.05)
    raise RuntimeError("本次工作者组仍有成员，保留现场等待核对")


def launch(root, commit, step):
    reg = get_reg(root, commit)
    if step != "infer":
        authorize_fit(root, step)
    lanes = phase_lanes(step)
    cards = cards_available()
    require(card_hashes(cards) == reg["cards"] and len(os.sched_getaffinity(0)) >= 64
            and shutil.disk_usage(root).free > 12_000_000_000, "显卡映射、CPU 或空间变化")
    require(not any((root/"events").glob(step+"-*")), "同一阶段不得重复启动")
    receipt = root/(step+"-start.json")
    require(not receipt.exists() and not (root/(step+"-done.json")).exists(), "已有阶段记录")
    run, signals = {}, []
    old = {s: signal.signal(s, lambda signum, frame: signals.append(signum))
           for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)}
    def observe():
        if signals:
            raise InterruptedError("主控中断")
        check_quiet(root)
        for lane, proc in run.items():
            code = child_status(proc)
            if code:
                print("halted", step, lane, code, flush=True)
                raise ValueError("工作进程中止")
    try:
        save(receipt, dict(time_ns=time.time_ns(), registration=sha(root/"registered.json"), lanes=lanes,
                           stage=step, dependency=manifest_dependency(root, step)))
        for lane in lanes:
            observe()
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES="", CUBLAS_WORKSPACE_CONFIG=":4096:8", OMP_NUM_THREADS="1",
                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1",
                       GIT_OPTIONAL_LOCKS="0", FORUM_OWNER=str(os.getpid()))
            cmd = [sys.executable, "-B", "scripts/forum_execute.py", "worker",
                   "--root", str(root), "--proof", reg["approval"], "--step", step, "--lane", lane]
            if lane.startswith("net"):
                idx = lane[3]
                env.update(FORUM_CARD_UUID=cards[idx], FORUM_CARD=idx)
                cmd = ["lab-run", idx, *cmd]
            run[lane] = subprocess.Popen(cmd, env=env, start_new_session=True)
        while True:
            observe()
            if all(child_status(p) is not None for p in run.values()):
                break
            time.sleep(.1)
        observe()
        require(all(p.wait() == 0 for p in run.values()), "未收齐成功退出码")
        confirm_gone(run.values())
        check_quiet(root)
        if signals:
            raise InterruptedError("主控中断")
        save(root/(step+"-done.json"), dict(start=sha(receipt), lanes=lanes,
             registration=sha(root/"registered.json"), time_ns=time.time_ns()))
    except BaseException:
        try:
            (root/"halt").touch(exist_ok=True)
        finally:
            stop_owned([p for p in run.values() if p.returncode is None])
        raise
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def manifest_dependency(root, step):
    return sha(root/({"screen": "registered", "confirm": "chosen", "infer": "released"}[step]+".json"))


def permit_worker(root, commit, step, lane):
    get_reg(root, commit)
    if os.environ.get("FORUM_OWNER") is not None:
        require(os.getppid() == int(os.environ["FORUM_OWNER"]) > 1 and os.getpgrp() == os.getpid(),
                "主控与独立进程组不符")
    launch_info = read(root/(step+"-start.json"))
    require(launch_info["registration"] == sha(root/"registered.json")
            and launch_info["stage"] == step and launch_info["lanes"] == phase_lanes(step)
            and launch_info["dependency"] == manifest_dependency(root, step)
            and lane in launch_info["lanes"] and not (root/(step+"-done.json")).exists(),
            "没有相符的阶段登记")
    try:
        run_lane(root, commit, step, lane)
    except BaseException:
        (root/"halt").touch(exist_ok=True)
        raise


def completed(root, step):
    started, ended = (root/(step+"-"+suffix+".json") for suffix in ("start", "done"))
    a, b = read(started), read(ended)
    require(a["stage"] == step and a["time_ns"] < b["time_ns"] < time.time_ns() and b["start"] == sha(started)
            and a["dependency"] == manifest_dependency(root, step)
            and a["registration"] == b["registration"] == sha(root/"registered.json")
            and a["lanes"] == b["lanes"] == phase_lanes(step), "阶段时间戳或凭据不符")


def interruptible(function, *args):
    """主控收到可捕获的终止信号时，保证进入 closed_read 的 finally。"""
    interrupted = []
    def stop(signum, frame):
        if not interrupted:
            interrupted.append(signum)
            raise InterruptedError("主控在解封阶段中断")
    old = {s: signal.signal(s, stop) for s in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT)}
    try:
        function(*args)
    finally:
        for sig, handler in old.items():
            signal.signal(sig, handler)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=("stage", "screen", "select", "confirm", "freeze", "release",
                                       "infer", "seal", "score", "worker"))
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--proof", required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--step", choices=("screen", "confirm", "infer"))
    ap.add_argument("--lane")
    args = ap.parse_args()
    root, action = args.root, args.action
    zone = Path("/mnt/lab/users") / Path.home().name / "gnntosnn-05a-forum"
    require(sys.platform == "linux" and os.geteuid() != 0 and root.parent == zone
            and zone.resolve(strict=True) == zone and root.resolve() == root and not root.is_symlink()
            and zone.stat().st_uid == os.geteuid() and zone.stat().st_mode & 0o077 == 0,
            "仅限服务器私有实验区")
    commit = version(SCRIPTS)
    if action != "worker":
        require(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and not args.lane and not args.step,
                "控制端不可见显卡")
    require(not subprocess.check_output(["git", "--no-optional-locks", "status", "--porcelain"]), "拒绝工作区修改")
    path = zone/"stage"/("approved-"+commit+".json")
    require(not path.is_symlink() and sha(path) == args.proof, "审批指纹不符")
    proof = read(path)
    require(root.name == proof["run"] and root.name.startswith("fit-") and
            proof["commit"] == commit and proof["prefix"] == "prefix-01", "运行或审批版本不符")
    if action == "stage":
        stage(root, commit, path, args.proof, card_hashes(cards_available()), private_source()/proof["prefix"])
    else:
        reg = get_reg(root, commit)
        require(reg["approval"] == args.proof and root.stat().st_mode & 0o077 == 0, "登记与审批不一致")
        if action in ("screen", "confirm", "infer"):
            launch(root, commit, action)
        elif action == "worker":
            require(os.environ.get("FORUM_OWNER") and os.environ.get("GIT_OPTIONAL_LOCKS") == "0",
                    "工作者缺主控或 Git 隔离设置")
            permit_worker(root, commit, args.step, args.lane)
        elif action in ("select", "freeze", "seal"):
            prior, task = {"select": ("screen", select), "freeze": ("confirm", freeze),
                           "seal": ("infer", seal_predictions)}[action]
            completed(root, prior)
            task(root, commit)
        else:
            require(args.checkpoint is not None, "须先核准封存凭据")
            func = release_input if action == "release" else score
            try:
                interruptible(func, root, commit, private_source()/proof["prefix"], proof, args.checkpoint)
            except BaseException:
                (root/"halt").touch(exist_ok=True)
                raise
    print("finished", action, commit, flush=True)


if __name__ == "__main__":
    main()
