"""05c 一次预测的资源检查。只允许低负载图形进程与本次前向共存。"""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from unittest.mock import patch

PREVIOUS = "7f66aa0b92edc49a26c7d69ab7b6a8a2030721af"
PLAN = "50e7f85789e5bdd475774f6b473cfe04e00ebebe"
ENTRY = "scripts/author_graphics.py"
TEST = "tests/test_author_graphics.py"
PROOF = "results/gin-author/graphics-test.json"
PERMIT = "tasks/05c-predict-approved.json"
ENV = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
       "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
       "OPENBLAS_NUM_THREADS": "1", "MKL_CBWR": "COMPATIBLE"}
FORMAT = "--format=csv,noheader,nounits"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def graphics_counts(text):
    """pmon -s u 中的 PID、命令名只在进程内用于解析，不写入回执。"""
    counts = {0: 0, 1: 0}
    seen, empty, jobs = set(), set(), set()
    for line in text.splitlines():
        fields = line.split()
        if not fields or (fields[0] == "#" and fields[1:2] in (["gpu"], ["Idx"])):
            continue
        require(len(fields) >= 10 and fields[0] in {"0", "1"}, "监测字段或卡号")
        card, pid, role = int(fields[0]), fields[1], fields[2]
        if pid == "-":
            require(card not in seen and set(fields[1:]) == {"-"}, "无效空行")
            empty.add(card)
        else:
            require(card not in empty and pid.isdigit() and int(pid) > 0 and role == "G"
                    and (card, pid) not in jobs, "存在非图形任务或进程信息有误")
            require(all(v == "-" or (v.isdigit() and int(v) <= 100) for v in fields[3:9])
                    and fields[9] not in {"-", "N/A"}, "进程状态未知")
            jobs.add((card, pid))
            counts[card] += 1
        seen.add(card)
    require(seen == {0, 1}, "监测必须覆盖两卡")
    return [counts[0], counts[1]]


def check_readings(devices, available, processes):
    require(len(devices) == len(available) == 2, "设备数量不符")
    for i, (dev, free) in enumerate(zip(devices, available, strict=True)):
        idx, name, used, util = (v.strip() for v in dev.split(","))
        slot, space = (v.strip() for v in free.split(","))
        require(idx == slot == str(i) and name == "NVIDIA RTX 6000D", "设备不匹配")
        require(all(x.isdigit() for x in (used, util, space)), "显卡读数未知")
        require(int(used) <= 2048 and int(space) >= 64000 and int(util) <= 10, "显卡负载超限")
    return graphics_counts(processes)


def smi(*args):
    return subprocess.check_output(["/usr/bin/nvidia-smi", *args], text=True, timeout=12,
                                   stderr=subprocess.STDOUT).strip()


def sample():
    require(all(os.environ.get(k) == v for k, v in ENV.items()), "数学库或设备环境变化")
    require(not smi("--query-compute-apps=pid", FORMAT), "采样前存在计算进程")
    processes = smi("pmon", "-c", "1", "-s", "u")
    available = smi("--query-gpu=index,memory.free", FORMAT).splitlines()
    devices = smi("--query-gpu=index,name,memory.used,utilization.gpu", FORMAT).splitlines()
    require(not smi("--query-compute-apps=pid", FORMAT), "采样后存在计算进程")
    counts = check_readings(devices, available, processes)
    return dict(devices=devices, free=available, graphics=counts,
                compute_before=0, compute_after=0, utc_ns=time.time_ns())


def observe(readings):
    require(not readings, "不可复用旧采样")
    for i in range(4):
        if i:
            time.sleep(60)
        row = sample()
        row["monotonic_ns"] = time.monotonic_ns()
        readings.append(row)
        print("resource sample", i+1, "of 4", flush=True)


def stable(readings):
    times = [r["monotonic_ns"] for r in readings]
    require(len(times) == 4 and all(b > a for a, b in zip(times, times[1:]))
            and times[-1]-times[0] >= 180_000_000_000, "观察时间或次数不足")


def fresh(home):
    for name in ("blind", "score", "reports/predicted.json", "reports/scored.json",
                 "reports/check-scored.json", "logs/bpredict.sh", "logs/bpredict.log",
                 "logs/bpredict.end", "logs/bpredict-run.sh"):
        require(not os.path.lexists(home/name), "旧许可已使用或存在后续产物")


def verify_approval(permit, prior, proof, digests, tested):
    require(permit["stage"] == prior["stage"] == "predict", "阶段不符")
    require({k: v for k, v in permit.items() if k not in {"graphics", "version"}} ==
            {k: v for k, v in prior.items() if k != "version"}, "原锁定字段变化")
    require(permit["version"] != prior["version"] and permit["graphics"] == {
        "replaces": PREVIOUS, "plan": PLAN, "tested": tested, **digests}, "资源许可不符")
    require(proof["tested"] == tested and proof["entry"] == digests["entry"] and
            proof["suite"] == digests["suite"] and proof["success"] is True and
            proof["cases"] > 0 and proof["device"] == "cpu", "离线验收不符")


def authorize(root, permit, git, digest):
    require(root == Path(__file__).resolve().parents[1] == Path.cwd() and
            Path(__file__).resolve() == root/ENTRY, "预测检出不符")
    tested = git("rev-parse", "HEAD^^")
    require(git("rev-parse", PLAN+"^") == PREVIOUS, "原许可链")
    git("merge-base", "--is-ancestor", PLAN, tested)
    changed = set(git("diff", "--name-only", PLAN, tested).splitlines())
    require(changed == {ENTRY, TEST} and
            git("diff", "--name-only", tested, "HEAD^") == PROOF, "预期外的变化")
    prior = json.loads(git("show", PREVIOUS+":"+PERMIT))
    proof = json.loads((root/PROOF).read_bytes())
    hashes = dict(entry=digest(root/ENTRY), suite=digest(root/TEST), evidence=digest(root/PROOF))
    verify_approval(permit, prior, proof, hashes, tested)


def invoke(blind, final_check):
    # 只在父进程中传入本次审定的资源策略。子进程由原程序重新启动解释器。
    with patch.object(blind, "check_gpu", final_check):
        return blind.main()


def main():
    from authorgin import access, blind, gate
    from countgin import schedule
    from countgin.base import ROOT, digest, record, stamp

    require(len(sys.argv) == 1 and blind.check_gpu is schedule.check_gpu and
            blind.schedule is schedule.schedule, "预测入口变化")
    version, permit = access.frozen("predict")
    authorize(ROOT, permit, gate.git, digest)
    home = access.home()
    fresh(home)
    log = home/"reports"/f"graphics-{version[:10]}-{time.time_ns()}.json"
    require(not os.path.lexists(log), "回执已存在")
    evidence = dict(commit=version, approval=digest(ROOT/PERMIT), started=stamp(),
                    graphics=permit["graphics"])
    saved = False

    def final_check():
        nonlocal saved
        require(not saved, "不得重复进入")
        fresh(home)
        evidence["final"] = sample()
        evidence["accepted"] = True
        evidence["checked"] = stamp()
        receipt = record(log, evidence)
        saved = True
        print(log.name, receipt, flush=True)
        return evidence["final"]["devices"]

    try:
        evidence["window"] = []
        observe(evidence["window"])
        stable(evidence["window"])
        fresh(home)
        invoke(blind, final_check)
        require(saved, "资源检查未执行")
    except Exception as exc:
        if not saved and not os.path.lexists(log):
            evidence.update(accepted=False, failure=type(exc).__name__, checked=stamp())
            print(log.name, record(log, evidence), flush=True)
        raise


if __name__ == "__main__":
    main()
