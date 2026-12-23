"""公开记录的独立算术核查。敏感性仅作描述，不改变 03d 的判定和取样。"""

import argparse
import json
import math
from hashlib import sha256
from pathlib import Path
from statistics import mean

ROOT = Path("results/stage1/static-bias")
SEEDS = (41, 95, 12, 35)
DS = ("mnist-sp", "cifar10-sp")
FAMILIES = {"original": ("gin",), "specified": ("s2", "s4"), "mlp": ("mlp",)}


def read(path):
    return json.loads(path.read_bytes())


def verify_sources(root, phase, summary):
    published = read(root / "published-100.json")
    files = sorted((root / phase).rglob("*.json"))
    if len(files) != 32 or len(published) != 32:
        raise ValueError("原始记录或清单数量不符")
    manifest = {m["record"]: m["tables"] for m in published}
    if len(manifest) != 32:
        raise ValueError("重复的记录哈希")
    cells = {}
    for path in files:
        r = read(path)
        cell, seed = r["cell"], r["seed"]
        prior = root / "100" / cell / path.name
        digest = sha256(prior.read_bytes()).hexdigest()
        if (path != root / phase / cell / f"seed{seed}.json"
                or r["phase"] != phase or r["validation"] is not False
                or r["commit"] != summary["commit"] or r["count"] != 1000
                or [z["c"] for z in r["rows"]] != [0, 1, 2]
                or manifest.pop(digest, None) != [z["locked"] for z in r["rows"]]):
            raise ValueError(f"记录与哈希清单不符 {path}")
        if phase == "100":
            source = root.parent / "pool-threshold" / phase / cell / path.name
            if r["sources"]["pool"] != sha256(source.read_bytes()).hexdigest():
                raise ValueError("参照来源不一致")
            for z, q in zip(r["rows"], read(source)["rows"], strict=True):
                old = {k: q[name]["channel"]["error"]
                       for k, name in (("old", "old"), ("node", "node"), ("pool", "new"))}
                if z["base"] != old or z["cal_graph_sha256"] != q["cal_graph_sha256"]:
                    raise ValueError("参照误差或校准图不一致")
        elif r["prior_sha256"] != digest:
            raise ValueError("确认图没有关联到原始记录")
        cells.setdefault(cell, {})[seed] = r["rows"]
    if (manifest or set(cells) != {f"{d}/{m}" for d in DS for ms in FAMILIES.values() for m in ms}
            or any(set(rows) != set(SEEDS) for rows in cells.values())):
        raise ValueError("数据集、图、模型或教师缺失")
    return cells


def reductions(cells, teacher=None, calibration=None):
    groups, details = {}, {}
    for cell, seeds in cells.items():
        def value(name):
            def error(z):
                if name in ("old", "node", "pool"):
                    return z["base"][name]
                return z["metrics"][name]["error"]
            return mean(mean(error(z) for z in batch if z["c"] != calibration)
                        for seed, batch in seeds.items() if seed != teacher)

        cc = value("CC")
        best = min(value(k) for k in ("old", "node", "pool", "old_CC", "CC", "pool_CC"))
        details[cell] = {f"{tag}.{label}": 1-value(model)/reference
                         for tag, reference in (("R", cc), ("strong", best))
                         for label, model in (("degree", "DC"), ("random", "RC"))}
    for family, models in FAMILIES.items():
        subset = [details[f"{ds}/{m}"] for ds in DS for m in models]
        groups[family] = {k: mean(v[k] for v in subset) for k in subset[0]}
    return groups


def compare_rounds(root):
    """仅做同样本的事后描述。03a 以 A 为起点，03d 主比较使用 03b 的 θ。"""
    folders = ("attribution/debug", "if-threshold/100", "pool-threshold/100")
    names = ("03a_A", "03b", "03c", "03d")
    datasets, teachers = {}, {}
    for ds in DS:
        values = {k: [] for k in names}
        teachers[ds] = {}
        for seed in SEEDS:
            file = Path(ds) / "gin" / f"seed{seed}.json"
            reports = [read(root.parent / folder / file) for folder in folders]
            reports.append(read(root / "100" / file))
            for field in ("weights_sha256", "indices_sha256", "calibration_sha256", "cell",
                          "config_sha256", "archive_sha256", "seed"):
                if any(r[field] != reports[0][field] for r in reports[1:]):
                    raise ValueError(f"各轮的 {field} 不同")
            if any(r["count"] != 1000 or r["validation"] is not False or r["steps"] != 4
                   or r["seed"] != seed or r["cell"] != f"{ds}/gin"
                   or [z["c"] for z in r["rows"]] != [0, 1, 2] for r in reports):
                raise ValueError("跨轮对照范围错误")
            correct = set()
            for a, b, c, d in zip(*(r["rows"] for r in reports), strict=True):
                if (a["methods"]["A"] != b["old"]
                        or not a["bounds"] == b["bounds"] == c["bounds"] == d["bounds"]
                        or b["new"]["channel"]["error"] != c["node"]["channel"]["error"]
                        or c["new"]["channel"]["error"] != d["base"]["pool"]):
                    raise ValueError("跨轮参照不一致")
                for k, v in zip(names, (a["methods"]["A"], b["new"], c["new"], d["metrics"]),
                                strict=True):
                    method, control = ("DC", "CC") if k == "03d" else ("degree", "channel")
                    for record in v.values():
                        # drop 按原教师减当前准确率保存。1000 张图对应每个正确样本 0.1 个点。
                        hits = (record["accuracy"] + record["drop"]) * 10
                        if not 0 <= hits <= 1000 or not math.isclose(hits, round(hits), abs_tol=1e-9):
                            raise ValueError("无法还原原始教师答对的样本数")
                        correct.add(round(hits))
                    values[k].append(dict(error=v[method]["error"], accuracy=v[method]["accuracy"],
                                          drop=v[method]["drop"], channel=v[control]["error"]))
            if len(correct) != 1:
                raise ValueError("同一教师跨校准或跨轮的准确率不一致")
            teachers[ds][str(seed)] = correct.pop()/10
        datasets[ds] = {k: {f: mean(z[f] for z in group) for f in group[0]}
                        for k, group in values.items()}
    best = {d: min(v["channel"] for v in table.values()) for d, table in datasets.items()}
    overall = {}
    for k in names:
        overall[k] = dict(
            mean_error=mean(t[k]["error"] for t in datasets.values()),
            reduction=mean(1-t[k]["error"]/t[k]["channel"] for t in datasets.values()),
            vs_common=mean(1-t[k]["error"]/best[ds] for ds, t in datasets.items()))
    return dict(datasets=datasets, teachers=teachers, common=best, overall=overall)


def compute(root):
    summary = read(root / "assessment.json")
    result = {"rounds": compare_rounds(root)}
    for phase, field in (("100", "debug"), ("101", "confirmation")):
        item = summary[field]
        if item is None:
            if phase != "101" or (root / phase).exists():
                raise ValueError("批次与公开记录不符")
            result[phase] = None
            continue
        cells = verify_sources(root, phase, summary)
        full = reductions(cells)
        if any(item["families"][f][k] != x for f, row in full.items() for k, x in row.items()):
            raise ValueError("未舍入降幅无法重现")
        main = full["original"]
        supported = all(main[f"{t}.degree"] >= .2 and main[f"{t}.random"] < .1
                        for t in ("R", "strong"))
        if supported != item["verdicts"]["primary"]:
            raise ValueError("主判定不符")
        result[phase] = dict(full=full,
                             omit_teacher={str(k): reductions(cells, teacher=k) for k in SEEDS},
                             omit_calibration={str(k): reductions(cells, calibration=k) for k in range(3)})
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    value = compute(ROOT)
    output = ROOT / "sensitivity.json"
    if args.write:
        output.write_text(json.dumps(value, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    elif value != read(output):
        raise ValueError("与敏感性记录不符")
    print("已核对所有原始记录、四轮同图对照、完整样本降幅、主判定及去掉单项的敏感性")
