"""03d 的来源链、单次校正、CPU 核验、锁表与放行检查。"""

import math
import re
from pathlib import Path

import torch

import if_threshold_io as node
import pool_threshold_io as pool
from attribution_io import CASES, output, read
from gnn2snn.convert.attribution import LAST
from gnn2snn.convert.static_bias import BASES, variants
from gnn2snn.static_bias_gate import assess
from gnn2snn.teachers.state import sha256

PLAN = "c4c631d095e68993c1d6ff2bb5eb105e705a8bfa"
SUPPLEMENT = "b6d84a07d8fa9df6a066de9da17842915e0680fa"
POOL = Path("results/stage1/pool-threshold")
POOL_COMMIT = "4c079bd0270f8af04057a173dca892976be78673"
CHECKS = pool.CHECKS


def source(cell, seed):
    path = output(POOL, "100", cell, seed)
    files = read(POOL / "published-100.json")
    digest = sha256(path)
    if len(files) != len(CASES) or files[CASES.index((cell, seed))] != digest:
        raise ValueError("03c 公开清单或记录不一致")
    record = read(path)
    pool.verify_row(record, POOL_COMMIT, "100", cell, seed)
    first, previous = pool.base_record(cell, seed)
    return dict(node=first, pool=digest), previous["rows"], record


def inputs(node_root, pool_root, cell, seed, c, first, second, device, *, double=False):
    name = Path("tables") / cell / f"seed{seed}" / f"c{c}.pt"
    old, first_plan = node.restore(node_root / name, first, device)
    _, second_plan = node.restore(pool_root / name, second, device)
    if (first["locked"]["old"] != second["locked"]["old"]
            or old.c != c or second_plan.c != c or not torch.equal(old.bounds, second_plan.bounds)):
        raise ValueError("旧表、校准种子或组界不一致")
    bases = dict(old=old, node=first_plan, pool=second_plan)
    for plan in bases.values():
        for table in (plan.offsets, *plan.tables.values()):
            for key, x in table.items():
                if x.dtype != torch.float or not torch.isfinite(x).all():
                    raise ValueError("已有表精度或值无效")
                if double:
                    table[key] = x.double()
    return bases


def signatures(plans):
    info = {}
    for k, v in plans.items():
        if not v["beta"] or any(not torch.isfinite(t).all() for t in (*v["beta"].values(), v["offset"])):
            raise ValueError("偏置或输出平移无效")
        info[k] = dict(beta_sha256=node.fingerprint(v["beta"]),
                       offset_sha256=node.fingerprint({"shift": v["offset"]}))
    return info


def freeze(path, plans):
    sig = signatures(plans)
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        raise FileExistsError(path)
    tmp = path.with_suffix(".partial")
    with tmp.open("xb") as f:
        torch.save(plans, f)
    tmp.replace(path)
    return dict(file_sha256=sha256(path), versions=sig)


def restore(path, sig, device):
    if sha256(path) != sig["file_sha256"]:
        raise ValueError("校正表文件不符")
    plans = torch.load(path, map_location=device, weights_only=True)
    if signatures(plans) != sig["versions"]:
        raise ValueError("各版偏置或平移不符")
    return plans


def check_hashes(lock, kind):
    if set(lock["versions"]) != set(variants(kind)):
        raise ValueError("缺失校正版本")
    hashes = [lock["file_sha256"]]
    for v in lock["versions"].values():
        if set(v) != {"beta_sha256", "offset_sha256"}:
            raise ValueError("缺少校正指纹")
        hashes.extend(v.values())
    if any(not re.fullmatch("[0-9a-f]{64}", h) for h in hashes):
        raise ValueError("校正表哈希格式错误")


def metadata(r, commit, phase, cell, seed):
    if r["spec"] != PLAN or r["phase"] != phase or r["validation"] is not False:
        raise ValueError("03d 方案或执行范围有误")
    node.metadata(dict(r, spec=node.PLAN), commit, phase, cell, seed)
    hashes, first, original = source(cell, seed)
    if r["sources"] != hashes or r["model"] != original["model"]:
        raise ValueError("与原锁表来源不同")
    return first, original


def max_difference(first, second):
    x, y = first["beta"], second["beta"]
    if (not x or x.keys() != y.keys() or any(x[k].shape != y[k].shape for k in x)
            or first["offset"].shape != second["offset"].shape):
        raise ValueError("两份校正表形状不一致")
    for v in (first, second):
        if any(not torch.isfinite(t).all() for t in (*v["beta"].values(), v["offset"])):
            raise ValueError("校正表存在非有限值")
    return dict(beta=max((v.double()-y[k].double()).abs().max().item() for k, v in x.items()),
                offset=(first["offset"].double()-second["offset"].double()).abs().max().item())


def verify_groups(check, bounds):
    a, b = check["bounds"], check["recomputed"]
    if (a != bounds or len(a) != 3 or len(b) != 3
            or not all(math.isfinite(x) for x in a+b)
            or check["floors"] != [6, 8, 10]
            or any([math.floor(v) for v in values] != check["floors"] for values in (a, b))
            or max(abs(x-y) for x, y in zip(a, b, strict=True)) != check["max_difference"]
            or not 0 <= check["max_difference"] <= 1e-10
            or check["nodes"] <= 0 or check["different_nodes"] != 0):
        raise ValueError("CPU 跨设备入度分组核验失败")


def prerequisites(root, commit):
    diffs = {}
    for i, cell in enumerate(CHECKS):
        r = read(root / f"check-{i}.json")
        _, pool_record = metadata(r, commit, "check-gin", cell, 41)
        if r["supplement"] != SUPPLEMENT:
            raise ValueError("跨设备核验补遗不符")
        verify_groups(r["group_check"], pool_record["rows"][0]["bounds"])
        original = read(POOL / f"check-{i}.json")
        if any(r[k] != original[k] for k in ("input_sha256", "cal_graph_sha256", *node.SCOPE)):
            raise ValueError("核验图或执行环境不符")
        if (r["device"] != "cpu" or r["dtype"] != "torch.float64" or r["c"] != 0
                or set(r["checks"]) != set(variants(r["model"]))):
            raise ValueError("双精度核验范围有误")
        check_hashes(r["locked"], r["model"])
        values = []
        for v in r["checks"].values():
            if (not 0 <= v["actual"] < math.inf or not 0 <= v["independent"] < math.inf
                    or v["error"] != abs(v["actual"] - v["independent"])):
                raise ValueError("双精度 E 不符")
            values.extend([v["error"], v["beta"], v["offset"]])
        if any(not 0 <= x <= 1e-10 for x in values) or max(values) != r["max_difference"]:
            raise ValueError("双精度独立核验超限")
        diffs[cell] = max(values)
    if set(root.glob("check-*.json")) != {root/f"check-{j}.json" for j in range(3)}:
        raise ValueError("核验清单不符")
    return diffs


def old_metrics(previous):
    names = {"old": "old", "node": "node", "pool": "new"}
    cal = {k: previous["cal_error"][v]["channel"] for k, v in names.items()}
    base = {k: previous[v]["channel"]["error"] for k, v in names.items()}
    return cal, base


def verify(r, commit, phase, cell, seed, prior=None):
    first, original = metadata(r, commit, phase, cell, seed)
    if (any(r[k] != original[k] for k in node.SCOPE)
            or (phase == "100" and r["input_sha256"] != original["input_sha256"])):
        raise ValueError("与 03c 的运行环境、配置或图不符")
    for a, b, z in zip(first, original["rows"], r["rows"], strict=True):
        if any(z[k] != b[k] for k in ("c", "bounds", "q", "cal_graph_sha256")):
            raise ValueError("校准图或阈值来源有误")
        if z["files"] != dict(node=a["locked"]["file_sha256"], pool=b["locked"]["file_sha256"]):
            raise ValueError("输入锁表哈希不符")
        check_hashes(z["locked"], r["model"])
        if phase == "100":
            cal, base = old_metrics(b)
            if (z["base"] != base or any(z["cal"][k] != cal[k] for k in BASES)
                    or not 0 <= z["replay"] < math.inf
                    or z["replay_difference"] != abs(z["replay"]-base["node"])):
                raise ValueError("旧参照被改变或重放差缺失")
            if r["model"] == "gin" and z["node_last_corrected"] != b["pooled"]["node"][LAST]["corrected"]:
                raise ValueError("03b 池化参照不同")
            if cell in CHECKS and seed == 41 and z["c"] == 0:
                if set(z["cpu_gap"]) != set(variants(r["model"])):
                    raise ValueError("单、双精度对照缺失")
                for row in z["cpu_gap"].values():
                    if set(row) != {"beta", "offset", "error"} or any(not 0 <= x < math.inf for x in row.values()):
                        raise ValueError("单、双精度差值不符")
            elif z["cpu_gap"] is not None:
                raise ValueError("无 CPU 参照时不应有差值")
        elif phase == "101":
            ref = prior["rows"][z["c"]]
            if (any(z[k] != ref[k] for k in ("cal", "locked", "files"))
                    or any(z[k] is not None for k in ("replay", "replay_difference", "cpu_gap"))):
                raise ValueError("101 必须复用已锁定的校正表")
        else:
            raise ValueError("只允许已登记的训练图")


def collect(root, commit, phase):
    if phase not in ("100", "101"):
        raise ValueError("仅限训练图")
    rows, files = [], []
    for cell, seed in CASES:
        path = output(root, phase, cell, seed)
        r = read(path)
        prior = None
        if phase == "101":
            p = output(root, "100", cell, seed)
            if sha256(p) != r["prior_sha256"]:
                raise ValueError("原始调试记录哈希不符")
            prior = read(p)
        verify(r, commit, phase, cell, seed, prior)
        if phase == "100" and seed == 41 and cell in CHECKS:
            expected = read(root / f"check-{CHECKS.index(cell)}.json")["checks"]
            z = r["rows"][0]
            for name, gap in z["cpu_gap"].items():
                if gap["error"] != abs(z["metrics"][name]["error"]-expected[name]["actual"]):
                    raise ValueError("单、双精度误差差值不符")
        rows.append(r)
        files.append(path)
    if set(files) != set((root/phase).rglob("*.json")):
        raise ValueError("额外或缺失训练图记录")
    return rows, assess(rows)


def manifest(root, rows):
    return [dict(record=sha256(output(root, "100", rec["cell"], rec["seed"])),
                 tables=[z["locked"] for z in rec["rows"]]) for rec in rows]


def release(root, commit, published):
    prerequisites(root, commit)
    rows, data = collect(root, commit, "100")
    if not data["verdicts"]["primary"]:
        raise ValueError("100 未通过，禁止 101")
    if not published or manifest(root, rows) != read(published):
        raise ValueError("需先公开 100 的逐次记录与锁表清单")
    return rows
