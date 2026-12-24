"""04e 仅比较真实训练、验证输入。禁止访问测试划分。"""
import json

import torch
import direct_guard as guard
from gin_inputs import check_inputs
from gin_study import matrix
from gnn2snn.teachers.state import revision, versions


def main():
    guard.check_sources()
    torch.set_num_threads(1)
    guard.thread_counts()
    base = guard.personal_dir()
    data = base / "cache/gnntosnn-stage0/graphs"
    if data.resolve(strict=True) != data:
        raise ValueError("非固定目录")
    out = dict(commit=revision(), versions=versions(), matrix=matrix(), splits=check_inputs(data))
    guard.write_record(base / "gnntosnn-04e-inputs.json", out)
    print(json.dumps([row["batches"] for row in out["splits"]]))


if __name__ == "__main__":
    main()
