"""单卡队列。失败时等待已启动的子进程退出并保留断点。"""
import argparse
import json
import subprocess
import sys
import time
from stage1 import cases, destination
from teachers import gpu_pids
from pathlib import Path
from gnn2snn.stage0 import require_clean
from gnn2snn.teachers.state import revision


def jobs(a):
    for i, (cfg, seed, s) in enumerate(cases()):
        if a.mode in ("cache", "train"):
            if s is None or (a.mode == "cache" and seed != 41):
                continue
            args = ["scripts/build_gin.py", a.data, a.out, cfg.dataset, str(s)]
            if a.mode == "train":
                args.append(str(seed))
            yield f"{cfg.dataset}-{s}-{seed}", args
        else:
            debug = a.mode == "debug"
            if debug and (s is not None or seed != cfg.seeds[0]):
                continue
            if destination(a.out, debug, cfg, seed, s).exists():
                continue
            yield str(i), ["scripts/stage1.py", a.data, a.out, a.teachers, str(i)] + (
                ["--debug"] if debug else [])


def run(a):
    require_clean()
    pending = list(jobs(a))
    live, errors, done = {}, [], []
    cpu = a.mode == "cache"
    folder = a.out / "status"
    folder.mkdir(parents=True, exist_ok=True)
    while True:
        for key, proc in list(live.items()):
            if proc.poll() is not None:
                (errors if proc.returncode else done).append(key)
                del live[key]
        while pending and not errors and len(live) < a.workers:
            if not cpu and gpu_pids(a.card) - {p.pid for p in live.values()}:
                break
            key, cmd = pending.pop(0)
            prefix = [] if cpu else ["lab-run", str(a.card)]
            with (folder / f"{a.mode}-{key}.log").open("a") as log:
                live[key] = subprocess.Popen(prefix + [sys.executable] + cmd,
                                              stdout=log, stderr=subprocess.STDOUT)
        status = dict(commit=revision(), done=done, live=list(live), errors=errors,
                      pending=len(pending), time=time.time())
        tmp = folder / f"{a.mode}.tmp"
        tmp.write_text(json.dumps(status))
        tmp.replace(tmp.with_suffix(".json"))
        if not live and (errors or not pending):
            return int(bool(errors))
        time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("cache", "debug", "train", "validation"))
    for name in ("data", "out", "teachers"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--card", type=int, default=0)
    parser.add_argument("--workers", type=int, choices=range(1, 9), default=8)
    sys.exit(run(parser.parse_args()))
