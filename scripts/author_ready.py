"""正式拟合前的只读核对。输入只有七个合成回执，不打开图、标签和任何模型。"""
import json
import os
import subprocess
import sys
from pathlib import Path

from authorgin import access, gate, race
from countgin.base import load_json, need, record, stamp
from countgin.schedule import check_gpu


def require_clean():
    base = gate.root()
    need(base.parent.name == "rank" and os.environ.get("MKL_CBWR") == "COMPATIBLE"
         and not (base/"fit").exists(), "独立目录或已有拟合")
    protected = [base/name for name in ("organize", "fit", "blind", "score", "source")]

    def guard(event, args):
        if event in ("open", "os.chmod") and isinstance(args[0], (str, bytes, os.PathLike)):
            target = Path(os.fsdecode(args[0])).resolve()
            need(not any(target.is_relative_to(p) for p in protected), "预检禁止访问实际材料")

    sys.addaudithook(guard)
    return base, gate.bound()


def capacity(activity):
    # 粗估每一格每轮成本。每张卡的最大并发是 4，运行检查在相同配置下计时。
    keys = [(x["method"], x["cell"]) for x in activity]
    need(len(set(keys)) == len(keys) == 56, "计时数据")
    costs = {i: (x["seconds"]/x["epochs"], x["full"]) for i, x in zip(keys, activity, strict=True)}
    projections = []
    for classical, modern in ((120, 36), (160, 70), (200, 100), (350, 300)):
        budgets = {}
        for name in ("gin", "gcn", "sage", "gat", "pna", "gated", "gt"):
            times = [costs[name, i][0]*(classical if costs[name, i][1] else modern)
                     for i in range(8)]
            # 每格筛一次，三次确认按最慢或中位成本，另给原四格复训留上界。
            central = sum(times)+3*sum(sorted(times)[3:5])/2
            worst = sum(times)+3*max(times)
            if name == "gin":
                central += 3*sum(times[:4])/4
                worst += 3*max(times[:4])
            budgets[name] = [central, worst]
        estimates = [sum(row[j] for row in budgets.values())*20/8/3600 for j in range(2)]
        projections.append(dict(step_epochs=classical, modern_epochs=modern,
                                estimated_hours=estimates, worker_seconds_per_fold=budgets))
    return projections


def main(base, version):
    need(os.environ["CUDA_VISIBLE_DEVICES"] == "", "父进程不使用 GPU")
    tests = json.loads(sys.argv[1])
    need(isinstance(tests, dict) and len(tests) == 7, "预检参数")
    env = gate.environment(True)
    race.preflight(dict(lock=version, tests=tests), base, env)
    access.worker_device(None)
    devices = check_gpu()
    for index in ("0", "1"):
        subprocess.run([sys.executable, "-B", "-m", "author_ready", "worker", index],
                       env=dict(os.environ, CUDA_VISIBLE_DEVICES=index), check=True)
    name, = [k for k in tests if k.startswith("gpu-test-")]
    case = load_json(base/"reports"/name, tests[name])
    doc = dict(commit=version, time=stamp(), tests=tests, environment=env,
               synthetic=True, passed=True, workers=["cpu", 0, 1], devices=devices,
               projection=capacity(case["activity"]))
    print(record(base/"reports"/("ready-"+version[:10]+".json"), doc))


if __name__ == "__main__":
    directory, rev = require_clean()
    if len(sys.argv) == 3:
        need(sys.argv[1] == "worker" and sys.argv[2] in ("0", "1"), "预检进程")
        dev = access.worker_device(int(sys.argv[2]))
        need(dev.type == "cuda" and dev.index == 0, "设备")
    else:
        main(directory, rev)
