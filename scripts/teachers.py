"""Linux 双卡队列。由断点、测试标记和正式 JSON 重建进度。"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from gnn2snn.stage0 import ROOT, configurations, eligible, read_score, require_clean
from gnn2snn.teachers.state import revision


def gpu_pids(card):
    output = subprocess.check_output([
        "nvidia-smi", "-i", str(card), "--query-compute-apps=pid", "--format=csv,noheader"
    ], text=True)
    return set(map(int, output.split()))


def priority(cfg):
    if cfg.node_task:
        return 8
    if cfg.model == "gcn_plus":
        return 128 if cfg.dataset == "mnist-sp" else 92
    return {"gin_plus": 39, "monet": 14, "gin": 12, "gcn": 10, "mlp": 9}[cfg.model]


def run(data, output, lock):
    require_clean()
    commit = revision()
    configs = sorted(configurations(), key=lambda pair: -priority(pair[1]))
    live, errors = {}, {}
    while True:
        for key, (card, proc) in list(live.items()):
            code = proc.poll()
            if code is not None:
                del live[key]
                if code or not (ROOT / "teachers" / key).with_suffix(".json").exists():
                    errors[key] = f"退出码 {code}，请检查日志"
        states, pending = {}, []
        for path, cfg in configs:
            gate = "waiting"
            for i, seed in enumerate(cfg.seeds):
                key = f"{cfg.dataset}/{cfg.model}/seed{seed}"
                file = (ROOT / "teachers" / key).with_suffix(".json")
                if key in live:
                    states[key] = f"gpu{live[key][0]}"
                elif file.with_suffix(".test-started.tmp").exists():
                    states[key] = "test-interrupted"
                elif key in errors:
                    states[key] = errors[key]
                elif file.exists():
                    score = read_score(file, cfg, seed, commit)
                    states[key] = "done"
                    if i == 0:
                        gate = "ready" if eligible(cfg, score) else "blocked"
                elif i and gate != "ready":
                    states[key] = gate
                else:
                    states[key] = "ready"
                    pending.append((bool(i), key, path, seed))
        for _, key, path, seed in sorted(pending, key=lambda item: item[0]):
            owners = {c: {p.pid for g, p in live.values() if g == c} for c in (0, 1)}
            card = next((c for c in sorted(owners, key=lambda c: len(owners[c]))
                         if len(owners[c]) < 8 and gpu_pids(c) <= owners[c]), None)
            if card is None:
                break
            folder = output / "full" / key
            cmd = ["lab-run", str(card), sys.executable, "scripts/train.py", "--full",
                   "--data", data, "--output", output, "--config", path, "--seed", str(seed)]
            if (folder / "checkpoint.pt").exists():
                cmd.append("--resume")
            elif folder.exists():
                # 首轮断点前中断，保留旧目录供核查。
                folder.rename(folder.with_name(f"{folder.name}.interrupted-{time.time_ns()}"))
            with (output / (key.replace("/", "-") + ".log")).open("ab") as log:
                proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                        pass_fds=(lock.fileno(),))
            live[key] = card, proc
            states[key] = f"gpu{card}"
        finished = not live and not pending
        status = dict(commit=commit, updated=time.time(), finished=finished, jobs=states)
        tmp = output / "status.tmp"
        tmp.write_text(json.dumps(status, indent=2), encoding="utf-8")
        tmp.replace(output / "status.json")
        if finished:
            return
        time.sleep(30)


if __name__ == "__main__":
    import fcntl

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "queue.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run(args.data, args.output, lock)
