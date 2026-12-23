"""任务 04 第二批。只从冻结记录读取 12 个设置，正式训练与独占计时分别执行。"""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path
from statistics import mean

import torch
from torch_geometric.loader import DataLoader

from direct_export import read
from direct_usage import REPORT, SETTINGS, report
from timing import direct_case

import direct_guard as guard
from direct_reference import check_clock, teacher

from gnn2snn.config import Config
from gnn2snn.direct_train.network import Direct
from gnn2snn.direct_train.records import check_files, check_identity, check_report
from gnn2snn.graphs import load_split
from gnn2snn.stage0 import configurations
from gnn2snn.teachers.engine import epoch_pass, optimization
from gnn2snn.teachers.state import revision, seed_all, sha256
from gnn2snn.teachers.train import fit, identity

FROZEN = "8c32ffc631872ee4a8a3df287adb71205f532145e7e347bfcb6dc9d14d5a6eb5"


@dataclass(frozen=True)
class Case:
    path: Path
    cfg: Config
    setting: dict
    seeds: tuple[int, ...]

    @property
    def key(self):
        return Path(self.cfg.dataset) / self.cfg.model / f"T{self.setting['steps']}"

    def raw(self, seed):
        if seed not in self.seeds:
            raise ValueError("种子不在计划内")
        return self.key.parent / f"seed{seed}" / self.key.name


def frozen():
    source = REPORT / "tuning-time.json"
    if sha256(source) != FROZEN:
        raise ValueError("与冻结提交中的调参来源不符")
    value = read(source)
    if report(value["windows"]) != value:
        raise ValueError("调参账目或设置不一致")
    return value


def cases():
    frozen()
    items = []
    for path, cfg in configurations():
        if not direct_case(cfg):
            continue
        base = read(SETTINGS / cfg.dataset / (cfg.model + ".json"))
        if base["steps"] != 4 or set(base) != {"steps", "kind", "threshold", "factor"}:
            raise ValueError("设置字段不符")
        two = cfg.model in ("gcn", "gin")
        items.append(Case(path, cfg, base, cfg.seeds if two else cfg.seeds[:2]))
        if two:
            items.append(Case(path, cfg, dict(base, steps=8), cfg.seeds[:2]))
    keys = [case.raw(s) for case in items for s in case.seeds]
    if len({c.key for c in items}) != 12 or len(keys) != 32 or len(set(keys)) != 32:
        raise ValueError("正式矩阵不符")
    return items


def check_timing(case, commit, clock):
    path, cfg, setting = case.path, case.cfg, case.setting
    check_identity(clock, path, cfg, case.seeds[0], commit, lr=cfg.lr * setting["factor"])
    check_clock(clock)
    baseline = teacher(case)[0]
    attempt = clock["attempt"]
    observations = attempt["observations"]
    old = clock["rejected"]
    if (clock["versions"] != baseline["versions"] or clock["threads"] != guard.THREADS
            or attempt["index"] != len(old) + 1 or attempt["status"] != "complete"
            or attempt["seconds"] != clock["seconds"] or len(observations) != 8
            or any(x["card"] != 0 or type(x["other_processes"]) is not int
                   or x["other_processes"] < 0 for x in observations)):
        raise ValueError("计时版本、线程、卡号或逐轮记录不符")
    for i, item in enumerate(old, 1):
        guard.check_rejection(i, item["attempt"], item["rejection"])
    if (clock["mode"] != "timing" or clock["direct"] != setting
            or clock["frozen_sha256"] != FROZEN or clock["selection"] != "best_validation"
            or any(k.lower().startswith("test") for k in clock)):
        raise ValueError("计时与冻结设置不一致")


def verify_clocks(plans, root, commit):
    """核齐同一提交、同一组冻结设置的全部计时，再允许正式训练。"""
    expected = [(root / "timing" / c.key).with_suffix(".json") for c in plans]
    if set((root / "timing").rglob("*.json")) != set(expected):
        raise ValueError("独占计时文件缺失或多余")
    for case, path in zip(plans, expected, strict=True):
        check_timing(case, commit, read(path))


def measure(case, data, device, root):
    """只装训练图，按冻结学习率、神经元和阈值训练 4 轮，舍去预热轮。"""
    file, attempt, rejected = guard.begin_attempt(root, case)
    setting, seed = case.setting, case.seeds[0]
    cfg = replace(case.cfg, lr=case.cfg.lr * setting["factor"])
    meta = identity(case.path, cfg, seed, device, True)
    meta.update(mode="timing", selection="best_validation", direct=setting, frozen_sha256=FROZEN,
                threads=guard.thread_counts(), rejected=rejected)
    seed_all(seed)
    train = load_split(data, cfg.dataset, "train")
    loader = DataLoader(train, batch_size=cfg.batch_size, shuffle=True, pin_memory=True,
                        generator=torch.Generator().manual_seed(seed))
    model = Direct(cfg, setting["steps"], setting["threshold"], setting["kind"]).to(device)
    opt, scheduler = optimization(model, cfg)
    def observe():
        obs = guard.check_card(timing=True)
        if obs["card"] != 0:
            raise RuntimeError("12 项计时只使用预定的 0 号卡")
        attempt["observations"].append(obs)

    times = attempt["seconds"]
    for i in range(4):
        observe()
        guard.write_record(file, attempt, update=True)
        if i == 1:
            torch.cuda.reset_peak_memory_stats(device)
        times.append(epoch_pass(model, loader, cfg, device, opt)["seconds"])
        if cfg.plus:
            scheduler.step()
        guard.write_record(file, attempt, update=True)
        observe()
        guard.write_record(file, attempt, update=True)
    attempt["status"] = "complete"
    meta.update(seconds=times, mean_seconds=mean(times[1:]), attempt=attempt,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    check_timing(case, revision(), meta)
    guard.write_record(file, attempt, update=True)
    return meta


def train(case, seed, data, root, device):
    key = case.raw(seed)
    work = root / "full" / key
    dest = root / "reports"
    target = (dest / key).with_suffix(".json")
    if (target.exists() or target.with_suffix(".test-started.tmp").exists()
            or target.with_suffix(".json.tmp").exists() or (work / "test-claim.json").exists()):
        raise FileExistsError(f"已有评测、占位或凭据，不能重复运行 {key}")
    resume = (work / "checkpoint.pt").is_file()
    if work.exists() and not resume:
        raise RuntimeError("已有训练目录却无轮末断点，保留现场并按 04b 复核")

    def preflight():
        guard.registry(root, FROZEN, revision())
        guard.check_storage(data, case.cfg.dataset, root)

    preflight()
    result = fit(case.path, data, root, seed, device, full=True, results=dest, resume=resume,
                 direct=case.setting, tuning=False, before_test=preflight)
    if result != read(target):
        raise ValueError("落盘报告不一致")
    check_report(result, case.path, case.cfg, seed, case.setting, tuning=False, commit=revision())
    check_files(root, result, case.cfg)


def preflight_versions(plans):
    speeds = {r["config_path"]: r["versions"] for r in read(REPORT / "speed.json")}
    for c in plans:
        guard.require_versions(teacher(c)[0]["versions"], speeds[c.path.as_posix()])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("list", "register", "timing", "train"))
    cli.add_argument("index", type=int, nargs="?")
    cli.add_argument("--data", type=Path)
    cli.add_argument("--root", type=Path)
    args = cli.parse_args()
    guard.check_sources()
    plans = cases()
    jobs = [(item, seed) for item in plans for seed in item.seeds]
    if args.mode == "list":
        for i, c in enumerate(plans):
            print("timing", i, c.key.as_posix())
        for i, (c, seed) in enumerate(jobs):
            print("train", i, c.key.as_posix(), seed)
        return
    guard.check_revision()
    torch.set_num_threads(1)
    guard.thread_counts()
    preflight_versions(plans)
    if args.root is None:
        cli.error("需要服务器个人输出目录 --root")
    root = args.root
    guard.registry(root, FROZEN, revision(), create=args.mode == "register")
    if args.mode == "register":
        print("已登记直接训练的冻结哈希和提交", FROZEN, revision())
        return
    size = len(jobs) if args.mode == "train" else len(plans)
    if args.index is None or not 0 <= args.index < size or not args.data or not args.root:
        cli.error("需要计划内的编号、--data 与 --root")
    if args.data.resolve(strict=True) != guard.personal_dir() / "cache/gnntosnn-stage0/graphs":
        raise ValueError("须使用核验过的个人数据目录")
    with guard.held_locks(root, args.mode, args.index):
        if args.mode == "train":
            verify_clocks(plans, root, revision())
        card = guard.check_card(timing=args.mode == "timing")
        if args.mode == "timing" and card["card"] != 0:
            raise ValueError("正式计时须在 0 号卡串行")
        device = torch.device("cuda")
        if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(device) != "NVIDIA RTX 6000D":
            raise RuntimeError("计时、训练须使用单张 RTX 6000D")
        if args.mode == "train":
            train(*jobs[args.index], args.data, root, device)
        else:
            case = plans[args.index]
            dest = (root / "timing" / case.key).with_suffix(".json")
            if dest.exists():
                raise FileExistsError(dest)
            guard.check_storage(args.data, case.cfg.dataset, root)
            value = measure(case, args.data, device, root)
            guard.write_record(dest, value)
            print(case.key, value["mean_seconds"], value["peak_allocated_bytes"])


if __name__ == "__main__":
    main()
