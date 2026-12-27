"""B 的集成测试。在独立的临时目录模拟审批、设备和两轮日程，完整走两库十折。"""
from contextlib import ExitStack
from functools import partial
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from unittest.mock import patch

import torch
from threadpoolctl import threadpool_info

from authorgin import access, audit, blind, check_chain, check_split, gate, pair, partition, race
from countgin import schedule
from countgin.base import check, digest, load_json, need, record, stamp
from countgin.features import kernel_library
from countgin.graphs import library
from countgin.isolation import metadata

STAGES = {"fit": (race, "fit", "fitted"), "predict": (blind, "blind", "predicted"),
          "score": (pair, "score", "scored")}


def guard():
    original = gate.root()
    need(original.parent.name == "rank" and os.environ["CUDA_VISIBLE_DEVICES"] == ""
         and os.environ["MKL_CBWR"] == "COMPATIBLE", "仅服务器 CPU")
    blocked = [original/item for item in ("organize", "fit", "blind", "score",
                                          "source/upstream/dataset.zip")]

    def deny(event, args):
        if event in ("open", "os.chmod") and isinstance(args[0], (str, bytes, os.PathLike)):
            p = Path(os.fsdecode(args[0])).resolve()
            need(not any(p.is_relative_to(x) for x in blocked), "不能打开真实材料")

    sys.addaudithook(deny)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    return original, gate.bound()


def git(p, *args):
    cmd = ["git", "-c", "user.name=synthetic", "-c", "user.email=synthetic@example.invalid",
           "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", *args]
    return subprocess.check_output(cmd, cwd=p/"fixture", text=True).strip()


def initialize(p, sha, env):
    for name in ("organize", "reports", "source/upstream", "fixture/tasks"):
        (p/name).mkdir(parents=True)
    # 空哨兵只用于在测试目录检查权限，绝无真实归档。
    (p/"source/upstream/dataset.zip").touch(mode=0)
    fake = p/"fixture"
    local = partial(git, p)
    local("init", "-q", "-b", "synthetic")
    record(fake/"identity.json", dict(only_synthetic=True, source=sha))
    local("add", "identity.json")
    local("commit", "-qm", "fixture")
    version = local("rev-parse", "HEAD")
    work = p/"organize"
    dll = library(work)
    kernel = kernel_library(work)
    meta = {}
    for key in gate.DATA:
        data, group = partition.structural(check_split.artificial(gate.DATA[key][2]), dll)
        fold, split = partition.assign(data["y"], group)
        files, closed = partition.write_folds(work/key, data, group, fold)
        meta[key] = dict(split=split, files=files, sealed=closed)
    sha_part = record(p/"reports/partition.json", dict(
        datasets=meta, kernel=digest(kernel), commit=version, environment=env))
    return record(p/"synthetic.json", dict(only_synthetic=True, commit=sha,
                                          lock=version, partition=sha_part))


def stand_in(p, stage):
    """使用另一个无远端的玩具 Git 目录，仅签本演练的测试标记。"""
    folder = p/"fixture"
    local = partial(git, p)
    head, prior = local("rev-parse", "HEAD"), local("rev-parse", "HEAD^")
    name = f"tasks/05c-{stage}-approved.json"
    request = load_json(folder/name)
    need(request["only_synthetic"] is True and request["version"] == prior
         and request["stage"] == stage and local("diff", "--name-only", prior, head) == name
         and not local("status", "--porcelain") and not local("remote"), "模拟审批不符")
    return head, request


def add_marker(p, stage, spec):
    local = partial(git, p)
    name = f"tasks/05c-{stage}-approved.json"
    record(p/"fixture"/name, dict(stage=stage, only_synthetic=True,
                                  version=local("rev-parse", "HEAD"), **spec))
    local("add", name)
    local("commit", "-qm", "synthetic-"+stage)
    return stand_in(p, stage)[0]


def dispatch(stage, run, module, folder, jobs):
    template, name, _ = STAGES[stage]
    need(module == template.__name__ and run == folder and run.name == name and
         jobs == template.order(), "派发入口")
    # 保留全部进程和角色，只把启动队列合并为单个 CPU 串行队列。
    cpu = {unit: (*details[:3], None) for unit, details in jobs.items()}
    with patch.object(schedule, "CPU_LANES", 1):
        schedule.schedule(stage, run, "author_exercise", folder, cpu)


def fake_device(gpu):
    need(os.environ["CUDA_VISIBLE_DEVICES"] == "" and
         all(t["num_threads"] == 1 for t in threadpool_info()), "CPU 验收")
    return None if gpu is None else torch.device("cpu")


def invoke(p, stage, sha, *worker):
    # 只在测试进程中替换临时材料、审批起点、外设和短程日程。实图脚本不导入本文件。
    need(p.resolve() == p and p.name == "gnntosnn-05c" and p.parent.name == "rank" and
         p.parents[2] == gate.root()/"tmp" and p.parents[1].name.startswith("exercise-"),
         "测试位置")
    manifest = load_json(p/"synthetic.json", os.environ["EXERCISE_SHA"])
    need(manifest["only_synthetic"] is True and manifest["commit"] == sha, "测试范围")
    program = STAGES[stage][0]
    data = {k: (a, 200, c) for k, (a, _, c) in gate.DATA.items()}
    with ExitStack() as layers:
        def stub(obj, name, value):
            layers.enter_context(patch.object(obj, name, value))
        layers.enter_context(patch.dict(gate.DATA, data))
        stub(access, "home", lambda: p)
        stub(access, "ROOT", p/"fixture")
        stub(access, "SPLIT_VERSION", manifest["lock"])
        stub(access, "SPLIT_SHA", manifest["partition"])
        stub(access, "git", partial(git, p))
        stub(access, "admit", partial(stand_in, p))
        stub(access, "worker_device", fake_device)
        stub(program, "schedule", dispatch)
        if program in (race, blind):
            stub(program, "check_gpu", lambda: ["synthetic-cpu"])
        if program == race:
            stub(race, "preflight", lambda auth, *_: need(auth["only_synthetic"], "演练范围"))
            stub(race, "work", partial(race.work, short=2))
        stub(audit, "recipe", check_chain.Tiny)
        if worker:
            program.worker(*worker)
        else:
            program.main()


def run(original, sha):
    env = gate.environment(True)
    scratch = Path(tempfile.mkdtemp(dir=original/"tmp", prefix="exercise-"))
    p = scratch/"rank/gnntosnn-05c"
    p.mkdir(parents=True, mode=0o700)
    base = initialize(p, sha, env)
    os.environ["EXERCISE_SHA"] = base
    manifest = load_json(p/"synthetic.json", base)
    spec = {k: manifest[k] for k in ("lock", "partition")}
    sizes = []
    start = stamp()
    for stage, (program, name, report) in STAGES.items():
        marker = add_marker(p, stage, spec)
        invoke(p, stage, sha)
        path = p/"reports"/(report+".json")
        rec = load_json(path)
        need(rec["commit"] == marker and rec["lock"] == spec["lock"], "审批或回执不符")
        need({x.stem for x in (p/name).glob("*.claim")} == set(program.order()), "缺进程")
        sizes.append(len(program.order()))
        spec[report] = digest(path)
        if stage == "fit":
            spec["trainer"] = marker
        elif stage == "predict":
            spec["predictor"] = marker
    need(sizes == [160, 40, 20] and len(rec["receipts"]) == 20 and
         all(len(folds) == 10 for folds in rec["counts"].values()), "计分清单")
    sealed = [q for key in gate.DATA for role in "HY" for q in (p/"organize"/key).glob(role+"*.npz")]
    need(len(sealed) == 40 and all(metadata(q)[-1] == 0 for q in sealed), "封存")
    print(record(original/"reports"/("exercise-"+sha[:10]+".json"),
                 dict(commit=sha, synthetic=True, started=start, closed=stamp(), environment=env,
                      jobs=sizes, verified=True, sealed=len(sealed), fits=load_json(
                          p/"reports/fitted.json", spec["fitted"])["fits"])))


if __name__ == "__main__":
    home, version = guard()
    if len(sys.argv) == 1:
        run(home, version)
    else:
        task = Path(sys.argv[1])
        which = next(k for k, (_, folder, _) in STAGES.items() if task.name == folder)
        invoke(task.parent, which, version, *sys.argv[1:])
