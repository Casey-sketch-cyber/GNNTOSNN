"""D15 专用双卡队列。原版 64 次的队列保留在原训练提交。"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from gnn2snn.stage0 import ROOT, d15_configurations, read_score, require_clean
from gnn2snn.teachers.state import revision


def gpu_pids(card):
    output = subprocess.check_output([
        "nvidia-smi", "-i", str(card), "--query-compute-apps=pid", "--format=csv,noheader"
    ], text=True)
    return set(map(int, output.split()))


def run(data, output, lock):
    require_clean()
    commit = revision()
    configs = d15_configurations()
    run_dir = output / "d15"
    results = ROOT / "d15" / "teachers"
    if len(configs) != 3 or any(cfg.seeds != (0, 1, 2, 3) for _, cfg in configs):
        raise ValueError("D15 只允许三个数据集各四次")
    live, errors = {}, {}
    while True:
        for key, (_, proc) in list(live.items()):
            code = proc.poll()
            if code is not None:
                del live[key]
                if code or not (results / key).with_suffix(".json").exists():
                    errors[key] = f"退出码 {code}，请检查日志"
        states, pending = {}, []
        for path, cfg in configs:
            for seed in cfg.seeds:
                key = f"{cfg.dataset}/{cfg.model}/seed{seed}"
                file = (results / key).with_suffix(".json")
                if key in live:
                    states[key] = f"gpu{live[key][0]}"
                elif (file.with_suffix(".test-started.tmp").exists()
                      or (not file.exists() and (run_dir / key / "test-claim.json").exists())):
                    states[key] = "test-interrupted"
                elif key in errors:
                    states[key] = errors[key]
                elif file.exists():
                    read_score(file, cfg, seed, commit, d15=True)
                    states[key] = "done"
                else:
                    states[key] = "ready"
                    pending.append((key, path, seed))
        for key, path, seed in pending:
            owners = {c: {p.pid for g, p in live.values() if g == c} for c in (0, 1)}
            card = next((c for c in sorted(owners, key=lambda c: len(owners[c]))
                         if len(owners[c]) < 8 and gpu_pids(c) <= owners[c]), None)
            if card is None:
                break
            folder = run_dir / key
            cmd = ["lab-run", str(card), sys.executable, "scripts/train.py", "--full",
                   "--data", data, "--output", output, "--config", path, "--seed", str(seed)]
            if (folder / "checkpoint.pt").exists():
                cmd.append("--resume")
            elif folder.exists():
                # 首轮断点前中断，保留旧目录供核查。
                folder.rename(folder.with_name(f"{folder.name}.interrupted-{time.time_ns()}"))
            with (run_dir / (key.replace("/", "-") + ".log")).open("ab") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                        pass_fds=(lock.fileno(),))
            live[key] = card, proc
            states[key] = f"gpu{card}"
        finished = not live and not pending
        status = dict(commit=commit, updated=time.time(), finished=finished, jobs=states)
        tmp = run_dir / "status.tmp"
        tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
        tmp.replace(run_dir / "status.json")
        if finished:
            if any(value != "done" for value in states.values()):
                raise RuntimeError("D15 有未完成任务，请核对 status.json，禁止重评测试集")
            return
        time.sleep(30)


if __name__ == "__main__":
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--d15", action="store_true", required=True, help="仅重训 12 份 GIN+")
    args = parser.parse_args()
    run_dir = args.output / "d15"
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.data, args.output, lock)
