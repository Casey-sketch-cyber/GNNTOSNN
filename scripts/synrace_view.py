"""从 05e 的封存汇总提取展示用数据。只读，标准输出，不参与评分。"""
import csv
import hashlib
import io
import json
from pathlib import Path
import sys


NEURAL = {"GIN-0": "gin0", "GIN-ε": "gineps", "GCN": "gcn",
          "GraphSAGE": "sage", "GAT": "gat", "PNA": "pna"}
GINS = ("gin0", "gineps")


def check(ok):
    if not ok:
        raise ValueError("report mismatch")


def read(name, expected):
    path = Path(name)
    check(path.is_file() and not path.is_symlink())
    raw = path.read_bytes()
    check(hashlib.sha256(raw).hexdigest() == expected)
    return raw


def make_rows(data):
    # 名次和差值均来自未舍入的正式报告。并列最强对手均列出。
    out = {}
    for key, cell in data["cells"].items():
        rows = []
        for name in cell["order"]:
            it = cell["results"][name]
            rows.append([name, it["rank"], f'{100*it["accuracy"]["mean"]:.3f}',
                         f'{100*it["pair"]["mean"]:.3f}', it["limited"]])
        other = [a for a in cell["order"] if a not in GINS]
        best_rank = cell["results"][other[0]]["rank"]
        best = [a for a in other if cell["results"][a]["rank"] == best_rank]
        diffs = {}
        for gin in GINS:
            cl = data["claims"][key+"/"+gin]
            diffs[gin] = {a: [f'{100*cl["comparisons"][a][k]:+.3f}'
                              for k in ("gap", "lower", "upper")] for a in best}
        check(len(rows) == 9 and len(other) == 7)
        out[key] = dict(rows=rows, best=best, diffs=diffs)
    check(len(out) == 16)
    return out


def confirmations(raw):
    # 按运行编号配对两个规模，只显示六个神经模型。每一行都是已经入选的确认模型。
    reader = csv.reader(io.StringIO(raw.decode("utf-8-sig")))
    check(len(next(reader)) == 13)
    joined = {}
    count = 0
    for task, size, part, name, bag, seed, grid, _, _, tr, va, acc, _ in reader:
        count += 1
        if name not in NEURAL:
            continue
        key = (task, size, NEURAL[name], int(bag), int(seed))
        info = (int(grid), float(tr), float(va))
        item = joined.setdefault(key, dict(info=info))
        check(item["info"] == info and part in ("held", "large") and part not in item)
        item[part] = float(acc)
    check(count == 1224 and len(joined) == 504)
    display, low = {}, {}
    for (task, size, name, bag, seed), item in sorted(joined.items()):
        idx = "/".join((task, size, name))
        grid, tr, va = item["info"]
        values = [tr, va, item["held"], item["large"]]
        check(all(0 <= v <= 100 for v in values))
        display.setdefault(idx, []).append([bag, seed, grid, *(f"{v:.3f}" for v in values)])
        low[idx] = low.get(idx, 0) + int(tr <= 52)
    check(len(display) == 48 and all(len(rows) == (16 if "/small/" in idx else 5)
                                     for idx, rows in display.items()))
    return display, low


def main():
    index_sha, = sys.argv[1:]
    files = json.loads(read("index.json", index_sha))["files"]
    data = json.loads(read("scores.json", files["scores.json"]))
    models, low = confirmations(read("model-scores.csv", files["model-scores.csv"]))
    print(json.dumps(dict(cells=make_rows(data), confirmations=models, train_le_52=low),
                     separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
