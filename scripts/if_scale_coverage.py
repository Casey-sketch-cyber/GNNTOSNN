"""04n 只从已留在服务器的读数核对逐种子图覆盖率，不调用网络。"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import fmean


def check_file(path, expected):
    data = path.read_bytes()
    if path.is_symlink() or hashlib.sha256(data).hexdigest() != expected:
        raise ValueError("探针标量指纹变化")
    return json.loads(data)


def coverage(root):
    summary = check_file(root/"probe-summary.json", "7a1045d374400f4f71ae3abc17855b83c8043f014eaf4616f6313dbc4335fbe2")
    result = {}
    for seed in range(1001, 1009):
        name = f"gcn-s-{seed}.json"
        obj = check_file(root/"probe"/name, summary["files"][name])
        stages = {}
        for step in (0, 32, 128):
            rows = [r for r in obj["rows"] if r["stage"] == step and r["d"] == 1.]
            if [r["batch"] for r in rows] != list(range(129, 137)):
                raise ValueError("测量批不齐")
            active = [r["fields"]["coverage"]*128 for r in rows]
            if not all(n.is_integer() and 0 <= n <= 128 for n in active):
                raise ValueError("覆盖率非法")
            stages[str(step)] = dict(
                covered=int(sum(active)), total=1024,
                metrics={k: fmean(r["fields"][k] for r in rows) for k in (
                    "head.1.silent", "head.3.silent", "head.2.weight.rms", "head.4.weight.rms",
                    "head.4.bias.rms", "sigma_c", "D_c")})
        result[str(seed)] = stages
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root", type=Path)
    print(json.dumps(coverage(cli.parse_args().root), indent=2, allow_nan=False))
