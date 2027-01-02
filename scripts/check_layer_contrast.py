"""04p 补充描述。拆分相同正则和读出配方下两种架构的增量差，不改变登记结论。"""
import json
from pathlib import Path
import sys

import numpy as np

from direct_export import read
from gcn_scale_verify import close, quantile
from gin_mech_stats import paired_cross
from gin_noise import require
from gnn2snn.teachers.state import sha256
from layer_data import project
from layer_results import archived, unpack
from readout_verify import resample


PATHS = [("IF-ReLU", "GI", "GR", "IT", "RT"),
         ("grid-ReLU", "GZ", "GR", "ZT", "RT"),
         ("IF-grid", "GI", "GZ", "IT", "ZT")]


def contrasts(hits, draws=50_000, seed=48401):
    """在相同的编号和图上比较，允许正负抵消。只报告未校正描述量。"""
    paths, pieces = {}, []
    for label, a, b, c, d in PATHS:
        group = [hits[k] for k in (a, b, c, d)]
        require(all(x.shape == (8, 5000) and np.isin(x, (0, 1)).all() for x in group),
                "需要八次同一验证集的正确位")
        va, vb, vc, vd = [x.astype(np.int16) for x in group]
        gin, gcn = va-vb, vc-vd
        delta = gin-gcn
        pieces.append(delta)
        interval = paired_cross(delta, seed, draws, {"nominal": .025})["nominal"]
        reference = resample(delta, seed, draws)
        close(interval, [quantile(reference, .025), quantile(reference, .975)])
        paths[label] = dict(tags=[a, b, c, d], gin=int(gin.sum())/400, gcn=int(gcn.sum())/400,
                            difference=int(delta.sum())/400, nominal95=interval,
                            per_seed=(delta.sum(axis=1)/50).tolist())
    require(np.array_equal(pieces[0], pieces[1]+pieces[2]), "逐图分解不符")
    return dict(status="posthoc_development", paths=paths, seed=seed, draws=draws,
                extra_graph_evaluations=0)


def compute(folder):
    meta = read(folder/"audit.json")
    require(meta["test_evaluations"] == 0 and meta["runs"] == 184
            and all(sha256(folder/f) == meta["files"][f] for f in ("registration.json", "records.json.gz")),
            "匿名材料有变化")
    hits, _ = unpack(read(folder/"registration.json"), archived(folder/"records.json.gz"))
    report = read(folder/"summary.json")
    require(sha256(folder/"summary.json") == read(folder/"verified.json")["summary"], "主表有变化")
    for k in {t for path in PATHS for t in path[1:]}:
        arm = report["arms"][k]
        require(not arm["guarded_flag"] and hits[k].sum(1).tolist() == arm["validation_counts"],
                "组受限或计数不符")
    return dict(summary=sha256(folder/"summary.json"), script_sha256=sha256(Path(__file__)),
                **contrasts(hits))


if __name__ == "__main__":
    require(sys.argv[1:] in (["summary"], ["verify"]), "显式指定操作")
    if sys.argv[1:] == ["summary"]:
        print(json.dumps(compute(project()/"export"), sort_keys=True, allow_nan=False))
    else:
        folder = Path("results/layer-heads")
        require(read(folder/"contrast.json") == compute(folder), "结构增量差不可复算")
        print("verified", len(PATHS), "posthoc contrasts")
