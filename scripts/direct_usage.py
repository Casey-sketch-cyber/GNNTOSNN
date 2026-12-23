"""调参占卡时段的单独账目。按卡合并重叠，不把并发进程的耗时相加。"""

import argparse
import json
import subprocess
from pathlib import Path

from direct_export import read, validate_public
from timing import direct_case
from gnn2snn.direct_train.records import TUNING_COMMIT
from gnn2snn.stage0 import configurations
from gnn2snn.teachers.state import sha256

REPORT = Path("results/direct")
SETTINGS = Path("configs/direct")


def union(intervals):
    spans = []
    for a, b in sorted(intervals):
        if type(a) is not int or type(b) is not int or not 0 <= a < b:
            raise ValueError("区间端点无效")
        if spans and a <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], b)
        else:
            spans.append([a, b])
    return spans


def accounting(windows, rows, speeds):
    primary = [w for w in windows if w["card"] == 1]
    if (len(primary) != len(rows) or {x["queue"] for x in primary} != set(rows)
            or len(windows) != len({w["queue"] for w in windows})
            or any(w["card"] not in (0, 1) for w in windows)):
        raise ValueError("主队列不齐、名称重复或卡编号错误")
    occupied = {}
    for card in (0, 1):
        merged = union((w["begin"], w["end"]) for w in windows if w["card"] == card)
        occupied[str(card)] = dict(spans=merged, seconds=sum(b-a for a, b in merged))
    if occupied["1"]["spans"][0][0] != 0:
        raise ValueError("起点应为主队列首次启动")
    joint = {r["config_path"]: r["joint"]["mean_seconds"] for r in speeds}
    stats = {}
    for key, info in rows.items():
        trials = info["trials"]
        epochs = sum(t["epochs"] for t in trials.values())
        if not trials or not info["selected"]:
            raise ValueError(f"{key} 尚未完成选型")
        # 这是以同网络、T=4 的独占 IF 速度折算训练轮数的参考估计，LIF 并未单独计时。
        seconds = joint[f"configs/{key}.json"] * epochs
        stats[key] = dict(candidates=len(trials), epochs=epochs, if_equivalent_seconds=seconds)
    return dict(cards=occupied, occupied_seconds=sum(x["seconds"] for x in occupied.values()),
                wall_seconds=max(w["end"] for w in windows), settings=stats,
                candidates=sum(s["candidates"] for s in stats.values()),
                epochs=sum(s["epochs"] for s in stats.values()),
                if_equivalent_seconds=sum(s["if_equivalent_seconds"] for s in stats.values()))


def capture(root):
    """本次实验的服务器文件时间，秒级精度，仅保留相对时间。"""
    windows = []

    def add(label, card, start, end):
        # 文件创建时刻不随追加日志变化。结束按单独的完成文件，日志正文不参与计算。
        first = int(subprocess.check_output(["stat", "-c", "%W", "--", str(start)]))
        last = end.stat().st_mtime_ns // 1_000_000_000
        if first <= 0 or last < first:
            raise ValueError(f"{label} 缺少有效的创建或完成时间")
        windows.append(dict(queue=label, card=card, begin=first, end=last))

    cases = [f"{c.dataset}/{c.model}" for _, c in configurations() if direct_case(c)]
    for i, key in enumerate(cases):
        add(key, 1, root / f"tune-{i}.log", root / key / "selected.json")
    if (root / "extra.log").exists():
        add("extra", 0, root / "extra.log", root / "extra.done")
    for folder in sorted(root.glob("assist[0-9]*")):
        if (folder / "exit").read_text().strip() != "0":
            raise ValueError(f"{folder.name} 辅助进程未正常结束，先核对")
        add(folder.name, 0, folder / "start.log", folder / "exit")
    zero = min(x["begin"] for x in windows if x["card"] == 1)
    for w in windows:
        w["begin"] -= zero
        w["end"] -= zero
    return windows


def report(windows):
    rows = read(REPORT / "tuning.json")
    speeds = read(REPORT / "speed.json")
    validate_public(rows, speeds, config_root=SETTINGS)
    hashes = {f: sha256(REPORT/f) for f in ("tuning.json", "speed.json")}
    return dict(training_commit=TUNING_COMMIT, sources=hashes, windows=windows,
                **accounting(windows, rows, speeds))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?")
    args = p.parse_args()
    dest = REPORT/"tuning-time.json"
    if args.root is not None:
        value = report(capture(args.root))
        with dest.open("x", encoding="utf8", newline="\n") as f:
            json.dump(value, f, allow_nan=False, indent=2)
            f.write("\n")
    else:
        value = read(dest)
        if report(value["windows"]) != value:
            raise ValueError("时段、哈希、候选或轮数不符")
    print(value["candidates"], value["epochs"], value["occupied_seconds"]/3600,
          value["if_equivalent_seconds"]/3600)
