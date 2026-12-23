"""任务 03a 的固定范围、权重核验、结果和单次运行标记。"""

import json
from dataclasses import asdict
from pathlib import Path

import torch

from gnn2snn.attribution_gate import C2_CASES, SEEDS, SETS, assess, c2_verdict, enabled_by, requested
from gnn2snn.config import Config
from gnn2snn.stage1 import Built, graphs
from gnn2snn.teachers import Teacher
from gnn2snn.teachers.state import revision, sha256, versions

SPEC = "70285c583f376bb234bd47eae999f5d81ac03e05"
ORIGINAL = Path("results/stage1")
CASES = [(k, s) for family in SETS.values() for k in family for s in SEEDS]


def read(path):
    return json.loads(path.read_bytes())


def start(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    path.with_suffix(".started").touch(exist_ok=False)


def finish(path, row):
    tmp = path.with_suffix(".partial")
    with tmp.open("x", encoding="utf8") as f:
        json.dump(row, f, allow_nan=False, ensure_ascii=False)
        f.write("\n")
    tmp.replace(path)


def original(cell):
    dataset, variant = cell.split("/")
    if variant in ("s2", "s4"):
        path = ORIGINAL / "builds" / dataset / variant / "conversion.json"
    else:
        path = ORIGINAL / "conversion" / dataset / f"{variant}.json"
    return read(path)


def previous_c2(model, seed):
    checks = original("cifar10-sp/" + model)["checks"]
    return next(x["convergence"]["1024"] for x in checks if x["seed"] == seed)


def source(cell, seed):
    dataset, variant = cell.split("/")
    if variant in ("s2", "s4"):
        record = ORIGINAL / "builds" / cell / f"seed{seed}.json"
    else:
        folder = Path("results/stage0")
        if variant == "gin_plus":
            folder /= "d15"
        record = folder / "teachers" / cell / f"seed{seed}.json"
    return read(record)


def snapshot(args, cell, seed, dtype):
    ds, variant = cell.split("/")
    build = variant in ("s2", "s4")
    model = "gin" if build else variant
    path = Path("configs") / ds / f"{model}.json"
    cfg = Config.load(path)
    row = source(cell, seed)
    if row["seed"] != seed or row["config"] != asdict(cfg):
        raise ValueError("教师设置不符")
    folder = args.stage / "builds" / cell if build else args.teachers
    weights = folder / row["weights_file"]
    if sha256(weights) != row["weights_sha256"]:
        raise ValueError("教师权重不符")
    net = Teacher(cfg).eval()
    net.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    net.to(device=args.device, dtype=dtype)
    info = dict(spec=SPEC, commit=revision(), cell=cell, seed=seed, model=model,
                teacher_commit=row["commit"], weights_sha256=row["weights_sha256"],
                config=asdict(cfg), config_sha256=row["config_sha256"],
                archive_sha256=row["archive_sha256"], versions=versions(),
                dtype=str(dtype), device=args.device,
                gpu=torch.cuda.get_device_name() if args.device == "cuda" else None,
                graphs_sha256={})
    if build:
        info["graphs_sha256"] = {k: row["build"][k]["sha256"] for k in ("train", "val")}
    return net, info


def dataset(args, info, split, *, validation=False):
    if split != "train" and not (split == "val" and validation):
        raise ValueError("调试仅限训练集，测试集禁止访问")
    ds = graphs(args.data, info["config"]["dataset"], split)
    if info["graphs_sha256"]:
        p = args.stage / "builds" / info["cell"] / f"{split}.pt"
        ds = Built(ds, p, info["graphs_sha256"][split])
    return ds


def output(root, split, key, seed):
    return root / split / key / f"seed{seed}.json"


def verify_row(row, commit, name, validation):
    if (row["spec"] != SPEC or row["commit"] != commit or row["phase"] != name
            or row["validation"] != validation):
        raise ValueError("版本或数据范围不符")
    original_row = source(row["cell"], row["seed"])
    for field in ("weights_sha256", "config", "config_sha256", "archive_sha256"):
        if row[field] != original_row[field]:
            raise ValueError(f"来源不一致 {field}")


def prerequisites(root, commit):
    rows = {}
    for tag, tol in (("check-gin", 1e-10), ("check-plus", 1e-12)):
        row = read(root / f"{tag}.json")
        verify_row(row, commit, tag, tag == "check-plus")
        if not (0 <= row["max_difference"] <= tol):
            raise ValueError(f"{tag} 复核失败")
        rows[tag] = row
    return rows


def collect(root, commit, phase, enabled=None):
    """验证范围只能从同一提交的完整调试记录导出。"""
    records = []
    val = phase.endswith("validation")
    if val and not enabled:
        raise ValueError("没有通过调试的读数")
    c2 = phase.startswith("c2-")
    cases = [("cifar10-sp/" + k, s) for k, s in C2_CASES] if c2 else CASES
    expected = set()
    for cell, seed in cases:
        if val and not c2 and not requested(cell, enabled):
            continue
        path = output(root, phase, cell, seed)
        expected.add(path)
        row = read(path)
        verify_row(row, commit, phase, val)
        if (row["cell"], row["seed"]) != (cell, seed):
            raise ValueError("位置与教师不匹配")
        if row["count"] != (64 if c2 else (5000 if val else 1000)):
            raise ValueError("图数不符")
        records.append(row)
    if set((root/phase).rglob("*.json")) != expected:
        raise ValueError("存在范围外记录")
    judge = c2_verdict if c2 else assess
    result = judge(records) if not val else judge(records, enabled)
    return records, result


def allowed(root, commit, c2=False):
    phase = "c2-debug" if c2 else "debug"
    records, result = collect(root, commit, phase)
    return enabled_by(result["verdicts"])
