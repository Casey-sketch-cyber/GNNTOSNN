"""用 PyG 处理四个数据集并核对全部划分，结果与权重分开存放。"""

import argparse
import json
from pathlib import Path

import torch_geometric

from gnn2snn.graphs.archives import ARCHIVES, prepare_raw
from gnn2snn.graphs.stats import measure
from gnn2snn.teachers.state import revision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--archives", type=Path, required=True)
    parser.add_argument("--download", action="store_true", help="从官方源下载缺失的归档")
    parser.add_argument("--output", type=Path, default=Path("results/stage0/data_stats.json"))
    args = parser.parse_args()
    report = {"commit": revision(), "pyg": torch_geometric.__version__, "datasets": {}}
    for name, (url, digest) in ARCHIVES.items():
        prepare_raw(args.data, args.archives, name, download=args.download)
        row = measure(args.data, name)
        report["datasets"][name] = {"url": url, "sha256": digest, **row}
        print(name, row["graphs"], row["in_degree"], row.get("raw_pos_range"), flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
