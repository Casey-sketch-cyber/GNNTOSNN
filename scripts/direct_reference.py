"""直接训练统一参照。读取公开记录，不重新评估教师。"""

import math
from statistics import mean

from direct_export import read
from gnn2snn.direct_train.records import check_identity
from gnn2snn.stage0 import D15_VARIANT, ORIGINAL_COMMIT, ROOT, read_score

D15 = "14e6e3ff76b7c12e1aa77e0511c18a5182302e6a"


def correct(percent):
    """两个测试划分均为 10,000 张图。"""
    n = round(percent * 100)
    if not 0 <= n <= 10000 or abs(percent * 100 - n) > 1e-8:
        raise ValueError("分数无法还原为一万张图的整数正确数")
    return n


def flagged(rows, teachers):
    s = sum(correct(x["test_score"]) for x in teachers)
    counts = [correct(x["test_score"]) for x in rows]
    n = len(counts)
    if len(teachers) != 4 or n not in (2, 4):
        raise ValueError("低分检查种子数量不符")
    return n*s - 4*sum(counts) >= 2000*n or any(s - 4*d >= 2000 for d in counts)


def check_clock(clock):
    times = clock["seconds"]
    if (len(times) != 4 or any(not math.isfinite(s) or s <= 0 for s in times)
            or not math.isclose(mean(times[1:]), clock["mean_seconds"], rel_tol=1e-12)
            or type(clock["peak_allocated_bytes"]) is not int or clock["peak_allocated_bytes"] <= 0):
        raise ValueError("独占计时、预热轮或峰值显存错误")


def teacher(case):
    cfg = case.cfg
    d15 = cfg.model == "gin_plus"
    base, commit = (ROOT / "d15", D15) if d15 else (ROOT, ORIGINAL_COMMIT)
    rows = [r for r in read(base / "timing.json") if r["config_path"] == case.path.as_posix()]
    if len(rows) != 1 or rows[0].get("variant") != (D15_VARIANT if d15 else None):
        raise ValueError("教师计时版本不一致")
    row = rows[0]
    check_identity(row, case.path, cfg, cfg.seeds[0], commit)
    check_clock(row["teacher"])
    items = []
    for seed in cfg.seeds:
        file = base / "teachers" / case.key.parent / f"seed{seed}.json"
        read_score(file, cfg, seed, commit, d15=d15)
        item = read(file)
        check_identity(item, case.path, cfg, seed, commit)
        if (item["epochs"] <= 0 or item["epochs"] != len(item["history"])
                or not 1 <= item["selected_epoch"] <= item["epochs"]
                or item["history"][item["selected_epoch"]-1]["val_score"] != item["val_score"]):
            raise ValueError("教师轮数或选中轮验证精度不符")
        best = max(item["history"], key=lambda h: h["val_score"])["epoch"] if cfg.plus else item["epochs"]
        if (item["selected_epoch"] != best or item["selection"] != ("best_validation" if cfg.plus else "last")
                or item["versions"] != row["versions"]):
            raise ValueError("教师选轮或软件版本不符")
        correct(item["test_score"])
        items.append(item)
    if len(items) != 4 or len({r["weights_sha256"] for r in items}) != 4:
        raise ValueError("教师应有四份独立记录")
    return row, items
