"""04p 事后诊断。对 IO 的整层静默给出与输入无关的充分条件，不读取图。"""
import json
from pathlib import Path
import sys

import torch

from direct_export import read
from gin_learn import check_checkpoint, folders, read_row
from gin_noise import require
from gin_study import content_hash
from gnn2snn.teachers.state import sha256
from layer_data import project
from layer_heads import Job, SEEDS
from layer_results import TRAIN, locked, verify_item, verify_reg


def certificate(state):
    # 第二个 IF 的上一层仅输出 0 或 1。用绝对值和故意放宽上界。
    w = state["head.2.weight"].detach().cpu().double()
    b = state["head.2.bias"].detach().cpu().double()
    require(w.shape == (36, 73) and b.shape == (36,) and torch.isfinite(w).all()
            and torch.isfinite(b).all(), "IO 中间层非法")
    upper = float((b.abs()+w.abs().sum(1)).max())*8
    # 阈值为 4。只在还有一倍安全裕量时给出肯定判断，未满足不等于一定发放。
    return dict(max_abs_charge_bound=upper, certified_silent=upper < 2.)


def inspect_io():
    locked()
    root = project()
    reg = read(root/"registration.json")
    verify_reg(reg)
    rows = {}
    for seed in SEEDS:
        job = Job("IO", seed)
        require(job.steps == 8 and job.params.threshold == 4, "时长或阈值变动")
        row = read_row(root, job, TRAIN)
        again = read(root/"reload"/(job.key+".json"))
        verify_item(row, again, job, reg, content_hash(reg))
        folder = folders(root, job)[0]
        path = folder/"last.pt"
        require(sha256(path) == row["last_sha256"], "断点摘要不符")
        selected = check_checkpoint(folder, row)
        end = torch.load(path, map_location="cpu", weights_only=True)["model"]
        rows[job.key] = dict(selected=certificate(selected), last=certificate(end),
                             selected_epoch=again["epoch"], val_correct=again["val"],
                             train_correct=again["train"], weights_sha256=again["weights"],
                             last_sha256=row["last_sha256"])
    return dict(training=TRAIN, script_sha256=sha256(Path(__file__)), steps=8, threshold=4,
                sufficient_bound_below=2, rows=rows, extra_graph_evaluations=0)


if __name__ == "__main__":
    require(sys.argv[1:] in (["summary"], ["verify"]), "须指定 summary 或 verify")
    result = inspect_io()
    if sys.argv[1:] == ["verify"]:
        require(read(Path("results/layer-heads/io-audit.json")) == result, "IO 摘要复算有差异")
        print("verified", len(result["rows"]), "IO")
    else:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
