"""在服务器核对每次试验再导出。--snapshot 只记中间进度，不生成配置。"""
import argparse
import json
import math
from pathlib import Path
from statistics import mean

from direct import choose, save
from timing import direct_case
from gnn2snn.direct_train.records import TUNING_COMMIT, check_files, check_identity, check_report
from gnn2snn.stage0 import configurations


def read(path):
    return json.loads(path.read_bytes())


def validate_trials(path, cfg, records, selected, snapshot=False):
    """只接受原搜索实际会访问的候选。并行计算不改变查表和打破平局的顺序。"""
    used = {}

    def score(factor, threshold, kind):
        key = f"{factor}-{threshold}-{kind}"
        if key not in records:
            raise StopIteration(key)
        if key not in used:
            setting = dict(factor=factor, threshold=threshold, kind=kind, steps=4)
            check_report(records[key], path, cfg, cfg.seeds[0], setting,
                         tuning=True, commit=TUNING_COMMIT)
            used[key] = records[key]["val_score"]
        return used[key]

    try:
        target = choose(score)
    except StopIteration as exc:
        if selected is not None or not snapshot:
            raise ValueError(f"{path} 缺少候选 {exc}") from exc
    else:
        if selected != target and not (snapshot and selected is None):
            raise ValueError(f"{path} 选择结果不符")
    if list(records) != list(used):
        raise ValueError(f"{path} 候选顺序不符或存在多余记录")


def validate_speed(rows, cases):
    if len(rows) != len(cases) or {r["config_path"] for r in rows} != {p.as_posix() for p, _ in cases}:
        raise ValueError("独占计时组合不全或有重复")
    configs = {p.as_posix(): (p, cfg) for p, cfg in cases}
    for row in rows:
        path, cfg = configs[row["config_path"]]
        check_identity(row, path, cfg, cfg.seeds[0], TUNING_COMMIT)
        if row["mode"] != "timing" or any(k.lower().startswith("test") for k in row):
            raise ValueError("计时提交或模式不符")
        for name in ("prototype", "joint"):
            d = row[name]
            if (len(d["seconds"]) != 3 or not all(math.isfinite(x) and x > 0 for x in d["seconds"])
                    or d["peak_allocated_bytes"] <= 0
                    or not math.isclose(mean(d["seconds"][1:]), d["mean_seconds"], rel_tol=1e-12)):
                raise ValueError("计时记录或预热轮不符")
        ratio = row["prototype"]["mean_seconds"] / row["joint"]["mean_seconds"]
        if not math.isclose(ratio, row["speedup"], rel_tol=1e-12):
            raise ValueError("加速倍数不符")


def validate_public(rows, speed, *, snapshot=False, config_root=None):
    cases = [(p, c) for p, c in configurations() if direct_case(c)]
    if set(rows) != {f"{cfg.dataset}/{cfg.model}" for _, cfg in cases}:
        raise ValueError("调参组合不符")
    validate_speed(speed, cases)
    for path, cfg in cases:
        key = f"{cfg.dataset}/{cfg.model}"
        row = rows[key]
        validate_trials(path, cfg, row["trials"], row["selected"], snapshot)
        if config_root is not None and read(config_root / (key + ".json")) != row["selected"]:
            raise ValueError(f"{key} 冻结配置不符")


def export(root, snapshot=False):
    rows, speed = {}, []
    for _, cfg in configurations():
        if not direct_case(cfg):
            continue
        key = f"{cfg.dataset}/{cfg.model}"
        folder = root / key
        trials, choice = folder / "trials.json", folder / "selected.json"
        speed.append(read(folder / "speed.json"))
        rows[key] = dict(trials=read(trials) if trials.exists() else {},
                         selected=read(choice) if choice.exists() else None)
    speed.sort(key=lambda x: x["config_path"])
    validate_public(rows, speed, snapshot=snapshot)
    for _, cfg in configurations():
        if not direct_case(cfg):
            continue
        key = f"{cfg.dataset}/{cfg.model}"
        folder = root / key
        if any(folder.rglob("test-claim.json")) or any(folder.rglob("*.test-started.tmp")):
            raise ValueError(f"{key} 调参期间出现测试标记")
        expected, checkpoints = set(), set()
        for name, row in rows[key]["trials"].items():
            work = folder / name
            src = work / "reports" / key / f"seed{cfg.seeds[0]}" / "T4.json"
            if read(src) != row:
                raise ValueError(f"{src} 与队列记录不符")
            check_files(work, row, cfg)
            expected.add(src)
            checkpoints.add(work / Path(row["weights_file"]).with_name("checkpoint.pt"))
        if not snapshot and (set(folder.glob("*/reports/*/*/*/*.json")) != expected
                             or set(folder.glob("*/full/*/*/*/*/checkpoint.pt")) != checkpoints):
            raise ValueError(f"{key} 队列外仍有训练结果")
    if snapshot and any(Path("configs/direct").glob("*/*.json")):
        raise FileExistsError("已有冻结配置，拒绝覆盖为未完成的快照")
    output = Path("results/direct")
    output.mkdir(exist_ok=True, parents=True)
    save(output / "speed.json", speed)
    save(output / "tuning.json", rows)
    if not snapshot:
        for key, row in rows.items():
            path = Path("configs/direct") / (key + ".json")
            path.parent.mkdir(exist_ok=True, parents=True)
            save(path, row["selected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path, nargs="?")
    p.add_argument("--snapshot", action="store_true")
    p.add_argument("--check", action="store_true", help="无需数据和权重，只核对仓库记录")
    args = p.parse_args()
    if args.check and args.root is None:
        validate_public(read(Path("results/direct/tuning.json")), read(Path("results/direct/speed.json")),
                        snapshot=args.snapshot, config_root=None if args.snapshot else Path("configs/direct"))
    elif args.root is not None and not args.check:
        export(args.root, args.snapshot)
    else:
        p.error("请提供服务器调参目录，或用 --check 复查仓库记录")
