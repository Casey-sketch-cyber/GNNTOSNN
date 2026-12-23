"""汇总已完成的候选，全部结束后才导出正式配置。"""
import argparse
import json
from pathlib import Path
from timing import direct_case
from direct import choose, save
from gnn2snn.stage0 import configurations


def export(root):
    rows, selected = {}, {}
    for _, cfg in configurations():
        if not direct_case(cfg):
            continue
        key = f"{cfg.dataset}/{cfg.model}"
        folder = root / key
        trials = folder / "trials.json"
        records = json.loads(trials.read_text()) if trials.exists() else {}
        for row in records.values():
            if not row["tuning"] or "test_score" in row or row["seed"] != cfg.seeds[0]:
                raise ValueError(key)
        choice = folder / "selected.json"
        if choice.exists():
            def score(f, t, k):
                return records[f"{f}-{t}-{k}"]["val_score"]
            selected[key] = choose(score)
            if selected[key] != json.loads(choice.read_text()):
                raise ValueError(key)
        rows[key] = dict(trials=records, selected=selected.get(key))
    output = Path("results/direct")
    output.mkdir(exist_ok=True, parents=True)
    save(output/"tuning.json", rows)
    if len(selected) == 8:
        for key, setting in selected.items():
            path = Path("configs/direct") / (key+".json")
            path.parent.mkdir(exist_ok=True, parents=True)
            save(path, setting)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    export(p.parse_args().root)
