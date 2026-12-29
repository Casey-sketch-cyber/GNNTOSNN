"""05c 人工暂停后只读核对。训练包和外测包都不开启，不输出验证结果。"""
from datetime import datetime
from hashlib import sha256
import math
import os
from pathlib import Path
import re
import stat
import subprocess
import sys

import numpy as np
import torch

from authorgin import access, audit, fitting, gate, legacy, models, race, recipes
from countgin.base import ROOT, canonical, digest, load_json, need, record, stamp
from countgin.isolation import metadata

HERE = Path(__file__).resolve().parent.parent
TRAINER = "efba4f8432c76b24a22470f4b1c5ed8ebb7c546f"
LOCK = "8845b2cbec3c79bcc12c0597f5b813ed9465e1f2"
FIRST = "dd7264f42100ef66baa88c4716adc0d102d12effbc9fb4f4166e965b75c6e6b7"
STOP = "224aa862203caf8ed1b39049eb3b56f1d46ed2e380d4a5b2828a1c94b619cea2"
LOGS = {"bfit.log": "b80d89fb8822821d3e834f3e1946b654bcb077fe8ed045e66a93c3b8f35e1210",
        "bfit.sh": "80d0e807b6069f02c7e476f319ac2baa3afaa44acfd6ece38ca663a5c7f2ed16",
        "bfit.end": "4355a46b19d348dc2f57c046f8ef63d4538ebb936000f3c9ee954a27460dd865"}
COMPLETE = tuple(u for u, (_, f, m, _) in race.order().items()
                 if m == "cpu" or (f < 2 and m in ("gcn", "gt")))
PREFIX = {**{f"{k}-{f}-gin": 2 for k in ("rb", "r5") for f in (0, 1)},
          "r5-0-pna": 9, "r5-1-pna": 8, "rb-0-pna": 9, "rb-1-pna": 6}


def fingerprint(obj):
    return sha256(canonical(obj)).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=HERE, text=True).strip()


def origins():
    need(ROOT == Path(os.environ["ROOT"])/"bfit" and sys.flags.safe_path and HERE != ROOT
         and HERE.parent == ROOT.parent and Path.cwd() == HERE, "双检出路径")
    for name, mod in tuple(sys.modules.items()):
        if name.split(".")[0] in ("countgin", "authorgin") and mod is not None:
            need(Path(mod.__file__).resolve().is_relative_to(ROOT/"scripts"), "训练模块来源")
    need(Path(__file__).resolve() == HERE/"scripts/author_pause_check.py", "清点模块来源")


def checked():
    origins()
    rev, auth = access.frozen("fit")
    need(rev == TRAINER and auth["lock"] == LOCK, "训练许可")
    git("merge-base", "--is-ancestor", TRAINER, "HEAD")
    need(not git("status", "--porcelain") and not git(
        "diff", "--name-only", TRAINER, "HEAD", "--", "scripts/authorgin", "scripts/countgin",
        "scripts/author_exercise.py", "scripts/author_verify_b.py",
        "configs/gin-author", "tasks/05c-fit-approved.json", "tasks/05c-gin-author.md",
        "tasks/05c-race.md", "tasks/05c-fit.md", "tasks/05c-fit-checks.md", "tasks/05c-score.md"),
        "调度器或冻结版本变化")
    return git("rev-parse", "HEAD"), auth


def directory(path):
    s = path.lstat()
    need(stat.S_ISDIR(s.st_mode) and path.resolve() == path and
         stat.S_IMODE(s.st_mode) == 0o700 and s.st_uid == os.getuid(), "目录隔离")


def inventory(path):
    """名称仅在服务器内存。按相对路径、内容和权限绑定每份文件。"""
    directory(path)
    data = {}
    for child in sorted(path.iterdir()):
        s = child.lstat()
        need(s.st_uid == os.getuid(), "非本人文件")
        if stat.S_ISDIR(s.st_mode):
            data[child.name] = inventory(child)
        else:
            mode = metadata(child)[-1]
            need(mode in (0o400, 0o600), "文件权限超界")
            data[child.name] = [mode, digest(child), s.st_size]
    return data


def unit_files(u):
    return [u, u+".log", u+".json", u+".claim"]


def prefix_steps(name, rows):
    seq = [(i, recipes.SCREEN) for i in range(8)]
    if len(rows) >= 8:
        picked = {min(rows[:8], key=recipes.selection)["cell"]}
        if name == "gin":
            picked.add(min(rows[:4], key=recipes.selection)["cell"])
        seq.extend((i, seed) for i in sorted(picked) for seed in recipes.REPEATS)
    return seq


def check_replay(cls, key, cfg, row, nt, device):
    """复核初始状态和抽批流，不执行分类或梯度计算。"""
    seed, avg = row["seed"], row["avg"]
    legacy.init_random(seed)
    net = models.build(cls, key, cfg, gate.DATA[key][2], avg, device)
    need(fitting.params(net) == row["init"], "初始权重")
    ids = np.arange(nt, dtype=np.int64)
    h = sha256()
    for _ in range(row["steps"]):
        h.update(legacy.batch_order(ids, cfg.batch).tobytes())
    need(h.hexdigest() == row["draws"], "抽批序列")


def prefix(cls, folder, u, nt, nv, count):
    """只能依次取出原版 fit 本来会调用的试验，拒绝额外或不完整文件。"""
    key, _, name, _ = race.order()[u]
    rows, files, initial, averages = [], set(), {}, {}
    for index in range(count):
        steps = prefix_steps(name, rows)
        need(index < len(steps), "前缀过长")
        cell, seed = steps[index]
        cfg = recipes.recipe(name, cell)
        path = folder/f"{name}-{cell}-{seed}.pt"
        note = path.with_name(path.name+".json")
        need(all(p.is_file() and metadata(p)[-1] == 0o400 for p in (path, note)), "前缀缺项")
        row = load_json(note)
        need(note.read_bytes() == canonical(row)+b"\n" and (row["method"], row["cell"], row["seed"],
             row["file"]) == (name, cell, seed, path.name), "前缀顺序")
        files.update((path.name, note.name))
        audit.trajectory(row, nv, True)
        need(row["avg"] == averages.setdefault(cfg.author, row["avg"]) and
             (not cfg.author or (row["avg"] == 0. and
              initial.setdefault(seed, row["init"]) == row["init"])), "初值或平均度")
        if seed in recipes.REPEATS:
            audit.result(row, nt, nv, folder, True)
        else:
            need("train_hits" not in row and "train_loss" not in row, "筛选多出复训字段")
        device = torch.device("cpu")
        check_replay(cls, key, cfg, row, nt, device)
        net, _ = fitting.reload(cls, path, row, TRAINER, key, device)
        need(all(bool(torch.isfinite(x).all()) for x in net.state_dict().values()), "权重非有限")
        rows.append(row)
    need(0 < count < len(prefix_steps(name, rows)) and
         files == {p.name for p in folder.iterdir()}, "多余或孤立文件")
    return rows


def log_trials(lines, method, rows):
    expected = [f"trial {method} {j} {round(r['seconds'], 2)}" for j, r in enumerate(rows, 1)]
    need(all(math.isfinite(r["seconds"]) and r["seconds"] > 0 for r in rows) and
         lines[:len(rows)] == expected and sum(s.startswith("trial ") for s in lines) == len(rows),
         "试验进度与计时")


def layout(tree, first, signal):
    wanted = {"started.json", "STOP"}
    for u in COMPLETE:
        wanted.update(unit_files(u))
    for u in PREFIX:
        wanted.update((u, u+".log", u+".claim"))
    need(set(tree) == wanted and tree["started.json"][:2] == [0o600, first]
         and tree["STOP"][:2] == [0o600, signal], "暂停目录或停止记录")
    for u in (*COMPLETE, *PREFIX):
        need(tree[u+".claim"][0] == tree[u+".log"][0] == 0o600 and
             all(item[0] == 0o400 for item in tree[u].values()), "单元文件权限")


def stopped(lines, n):
    need(lines[n] == "Traceback (most recent call last):" and
         lines[-1] == "ValueError: 排程中断" and
         sum(s.startswith("Traceback ") for s in lines) == 1 and
         any('need(not stop.exists()' in s for s in lines[n:]) and
         not any(re.match(r"^[\w.]*(?:Error|Exception):", s) for s in lines[:-1]),
         "非人工中断")


def snapshot(run, cls, partition, first, signal, end):
    tree = inventory(run)
    layout(tree, first, signal)
    initial = load_json(run/"started.json", first)
    need(initial["commit"] == TRAINER and initial["lock"] == LOCK and
         canonical(initial["jobs"]) == canonical(race.order()) and
         canonical(initial["recipes"]) == canonical(recipes.ledger()), "原始训练版本或配方")
    now = datetime.fromisoformat(initial["started"]).timestamp()
    end_ns = end.stat().st_mtime_ns
    complete, partial = {}, {}
    for u in (*COMPLETE, *PREFIX):
        key, fold, name, gpu = race.order()[u]
        spec = partition["datasets"][key]
        sizes = spec["split"]["fold_n"]
        nv = sizes[(fold+1) % 10]
        nt = sum(sizes)-nv-sizes[fold]
        claim = load_json(run/(u+".claim"))
        begun = datetime.fromisoformat(claim["started"]).timestamp()
        log_ns = (run/(u+".log")).stat().st_mtime_ns
        need(claim["worker"] == u and now <= begun <= log_ns/1e9 and log_ns <= end_ns, "认领时序")
        lines = (run/(u+".log")).read_text().splitlines()
        folder = run/u
        if u in PREFIX:
            n = PREFIX[u]
            stopped(lines, n)
            rows = prefix(cls, folder, u, nt, nv, n)
            log_trials(lines, name, rows)
            need(all(begun <= p.stat().st_mtime and p.stat().st_mtime_ns <= log_ns for p in folder.iterdir()),
                 "中断记录时序")
            partial[u] = dict(count=n, evidence=fingerprint(tree[u]))
            continue
        info, receipt = access.frozen_log(run, u)
        inputs = {f"{key}/{r}{fold}.npz": spec["files"][f"{r}{fold}.npz"] for r in "TV"}
        need(info["commit"] == TRAINER and
             (info["key"], info["fold"], info["family"], info["gpu"]) == (key, fold, name, gpu)
             and info["files"] == inputs and info["opened"] == sorted(inputs)
             and (info["nt"], info["nv"]) == (nt, nv) and 0 < info["majority"] < nt
             and begun <= datetime.fromisoformat(info["closed"]).timestamp() <= end_ns/1e9,
             "完整单元来源")
        result = info["result"]
        if name == "cpu":
            audit.verify_classic(result, nt, nv, folder)
            wanted = {f"{m}-{i}.json" for m in recipes.CLASSIC
                      for i in range(len(recipes.TRAD[m]))}
            wanted.update(m+".pkl" for m in recipes.CLASSIC)
            trials = 200
        else:
            audit.verify_neural(result, name, nt, nv, folder)
            log_trials(lines, name, result["rows"])
            for row in result["rows"]:
                fitting.reload(cls, folder/row["file"], row, TRAINER, key, torch.device("cpu"))
            wanted = {r["file"]+suffix for r in result["rows"] for suffix in ("", ".json")}
            trials = len(result["rows"])
        need(set(tree[u]) == wanted, "完整单元文件清单")
        complete[u] = dict(receipt=receipt, count=trials,
                           evidence=fingerprint({n: tree[n] for n in unit_files(u)}))
    total = sum(z["count"] for z in complete.values()) + sum(PREFIX.values())
    need(total == 4128 and len(complete) == 28 and len(partial) == 8 and
         sum(PREFIX.values()) == 40, "暂停数量不符")
    times = {str(p.relative_to(run)): p.stat().st_mtime_ns for p in run.rglob("*") if p.is_file()}
    return dict(tree=fingerprint(tree), times=fingerprint(times), complete=complete,
                partial=partial, trials=total, sealed=fingerprint(initial["sealed"]))


def start_checks(base, auth, run):
    for name, value in LOGS.items():
        path = base/"logs"/name
        need(metadata(path)[-1] == 0o600 and digest(path) == value, "人工停止日志")
    need(all(not os.path.lexists(base/t) for t in ("blind", "score", "reports/fitted.json",
         "reports/predicted.json", "reports/scored.json")), "已有后续阶段")
    start = load_json(run/"started.json", FIRST)
    env = access.parent_env()
    need(start["environment"] == env and access.secure("HY") == start["sealed"], "起始封存或环境")
    race.preflight(auth, base, env)
    return start


def inspection():
    home = access.home()
    need(os.environ["CUDA_VISIBLE_DEVICES"] == "" and len(sys.argv) == 2, "仅服务器 CPU")

    def deny(event, args):
        if event in ("open", "os.chmod") and isinstance(args[0], (str, bytes, os.PathLike)):
            path = Path(os.fsdecode(args[0])).resolve()
            need(not path.is_relative_to(home/"organize") and path.suffix != ".npz"
                 and path.name != "dataset.zip", "禁止读取样本")
            if path.is_relative_to(home/"fit"):
                need(event == "open" and not (args[2] & (os.O_WRONLY | os.O_RDWR | os.O_TRUNC |
                     os.O_CREAT | os.O_APPEND)), "暂停记录只读")

    sys.addaudithook(deny)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    sha, auth = checked()
    need(sha == sys.argv[1], "清点提交未核对")
    access.worker_device(None)
    begin = stamp()
    run = home/"fit"
    start = start_checks(home, auth, run)
    cls, _ = gate.official()
    report = snapshot(run, cls, access.partition(), FIRST, STOP, home/"logs/bfit.end")
    need(access.secure("HY") == start["sealed"] and fingerprint(inventory(run)) == report["tree"],
         "清点期间现场有变化")
    note = dict(controller=sha, trainer=TRAINER, lock=LOCK, first=FIRST, signal=STOP,
                partition=auth["partition"], program=digest(Path(__file__)), logs=LOGS,
                began=begin, ended=stamp(), checked=report, sealed=40, verified=True,
                checked_train_diagnostics="type_range_finiteness_only", scores_recomputed=False)
    name = f"pause-check-{sha[:10]}.json"
    print(name, record(home/"reports"/name, note), flush=True)


if __name__ == "__main__":
    try:
        inspection()
    except Exception as exc:
        # 复训格号可能出现在权重名中，错误不回显文件名和原始值。
        import traceback
        print("inspection failed", type(exc).__name__,
              [(f.name, f.lineno) for f in traceback.extract_tb(exc.__traceback__)], flush=True)
        raise SystemExit(1) from None
