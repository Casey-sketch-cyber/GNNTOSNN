"""03c 的事后敏感性核查。只读种子 100 的公开记录，不改已登记的判定。"""

import argparse
import json
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean

ROOT = Path("results/stage1/pool-threshold")
SEEDS = (41, 95, 12, 35)
FAMILIES = {"original": ("gin",), "specified": ("s2", "s4"), "mlp": ("mlp",)}


def read(path):
    return json.loads(path.read_bytes())


def reductions(cells, *, teacher=None, calibration=None, replay=False):
    effects = {}
    for cell, records in cells.items():
        def avg(fn):
            return mean(mean(fn(z) for z in rows if z["c"] != calibration)
                        for seed, rows in records.items() if seed != teacher)

        def channel(method):
            if replay and method != "new":
                return avg(lambda z: z["replayed"][method])
            return avg(lambda z: z[method]["channel"]["error"])

        common = channel("new")
        strong = min(common, channel("node"), channel("old"))
        effects[cell] = {}
        for g in ("degree", "random"):
            x = avg(lambda z: z["new"][g]["error"])
            effects[cell][f"R.{g}"] = 1 - x/common
            effects[cell][f"R**.{g}"] = 1 - x/strong

    def family(models):
        rows = [effects[f"{d}/{m}"] for d in ("mnist-sp", "cifar10-sp") for m in models]
        return {k: mean(v[k] for v in rows) for k in rows[0]}

    return {name: family(models) for name, models in FAMILIES.items()}


def compute(root):
    cells = defaultdict(dict)
    files = sorted((root / "100").rglob("*.json"))
    hashes = sorted(sha256(f.read_bytes()).hexdigest() for f in files)
    if len(files) != 32 or hashes != sorted(read(root / "published-100.json")):
        raise ValueError("逐份记录与已发布清单不符")
    for file in files:
        row = read(file)
        key, seed = row["cell"], row["seed"]
        if (file != root / "100" / key / f"seed{seed}.json"
                or [r["c"] for r in row["rows"]] != [0, 1, 2]):
            raise ValueError(file)
        cells[key][seed] = row["rows"]
    if len(cells) != 8 or any(set(records) != set(SEEDS) for records in cells.values()):
        raise ValueError("教师记录缺漏")
    full = reductions(cells)
    published = read(root / "assessment.json")["debug"]["families"]
    for name, values in full.items():
        if any(v != published[name][k] for k, v in values.items()):
            raise ValueError("完整数据计算不一致")
    return dict(full=full, replay=reductions(cells, replay=True),
                omit_teacher={str(s): reductions(cells, teacher=s) for s in SEEDS},
                omit_calibration={str(c): reductions(cells, calibration=c) for c in range(3)})


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    values = compute(ROOT)
    dest = ROOT / "sensitivity.json"
    if args.write:
        dest.write_text(json.dumps(values, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")
    elif values != read(dest):
        raise ValueError("敏感性复核与归档不符")
    print("已核对完整样本、重放读数和七次去掉一项后的结果")
