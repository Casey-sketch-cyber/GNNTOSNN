"""04f 复核附录。只复测整数不一致的验证集，不改变训练或选轮。"""
import hashlib
import math
import re
import shutil
from pathlib import Path

import numpy as np
import torch

from direct_export import read
from gnn2snn.teachers.state import sha256
from gin_inputs import SIZES, make_loader
from gin_mech_probe import packed_bits, unpack_bits
from gin_study import validation_count

PASSES = 10
FIRST = "gin-s-s805-T8"
PRIOR_CODE = "8d658dfec80ea9cace22da84d603b5c78cedc635"
OLD_REG = "9f913396437852523cea72be303737ccbdd7502722fb241c63185cd6f5b7fdb8"
ORIGINALS = {
    "gin-a-s801-T0": "e98e99d876445acfdde5dd29757002bcabb49ceb29ff57be8b8625380237d433",
    "gin-a-s802-T0": "5273979b9c3b088756a2acde5b284693ff9bc72d87cb582348f265944770c53d",
    "gin-a-s803-T0": "4bef34de8b91b2c62fff9c5282800d134886e22b6f812db8fc9a7d09179d0080",
    "gin-a-s804-T0": "169e3a811f4bfa19f63dd0b4233aa5e8148fe932ec0f90e84144bd84fad4b704",
    "gin-a-s805-T0": "6a9fda4af7f0337e41ab0b843b7ab10bcfd986745bced739e022b92bf511b702",
    "gin-a-s806-T0": "88e7619a7fa3d9b6eb11e3b255eabcbb55a1779ee5b636fcaeed54c2fbb3d3dc",
    "gin-s-s801-T8": "b18b6c98f7cf3d88f89fe153bd5163f67c50e3c92e357429cba75dba17b3724a",
    "gin-s-s802-T8": "77d6c71449d016c1581aebafabd7cbbc4a8ecffbb90b85143abd29c89319ad87",
    "gin-s-s803-T8": "fac8605534ddef5a49c47719c59dc312b69b10b5214ccf21b53d12ec416e98a6",
    "gin-s-s804-T8": "66d232960656843e1cacbffa0f48d9881351b9ecd834da4895d6a6e892a457bc",
    "gin-s-s805-T8": "c09c511795a2f33b5d63f7043b38fb5b55b4127bd8b4addbf4cda864c3bd10c2"
}
ADDENDUM = Path("tasks/04f-recheck.md")


FIRST_DIR = "gnntosnn-04f-mechanism"
DIAGNOSTIC = "e17a2590589731e8c7ec47071810aa040c4fa9d9"
ORIGINAL_REPLAY = "5d253f9c0b164469c8ff5a9af521d03821c7a5e758bf24425e634361f0d14b26"
DETERMINISTIC = "c559ab55ea35084850b056df71be5431681cd89eadb17bd1c3cf905ae472706f"
RULE = Path("tasks/04f-numerics.md")
RULE_LOCK = "bd4fe05d5644c6415c5d34cfc561fef515eeda7c"


def inherited():
    return {**{f"probes/{k}.json": v for k, v in ORIGINALS.items()},
            "previous.json": OLD_REG, f"replays/{FIRST}.json": ORIGINAL_REPLAY,
            "deterministic.json": DETERMINISTIC}


def inherit(base, root):
    old = base / FIRST_DIR
    mapping = {"previous.json": "registration.json", f"replays/{FIRST}.json": "diagnostic/original.json",
               "deterministic.json": "diagnostic/deterministic.json"}
    for name, expected in inherited().items():
        src = old / mapping.get(name, name)
        dest = root / name
        if (src.resolve(strict=True) != src or sha256(src) != expected or dest.exists()
                or dest.is_symlink()):
            raise ValueError("原始记录缺失、改变或存在目标")
        dest.parent.mkdir(exist_ok=True)
        shutil.copyfile(src, dest)
        if sha256(dest) != expected:
            raise ValueError("移交失败")


def validate_legacy(root, meta):
    for name, expected in inherited().items():
        path = root / name
        if path.is_symlink() or sha256(path) != expected:
            raise ValueError("原有计时、首测或诊断改变")
    previous = read(root / "previous.json")
    if previous["commit"] != PRIOR_CODE or previous["name"] != FIRST_DIR or any(
            meta[k] != v for k, v in previous.items() if k not in ("name", "commit")):
        raise ValueError("初始矩阵或预算改变")
    fixed = read(root / "deterministic.json")
    default = read(root / "replays" / f"{FIRST}.json")
    if (len(fixed["passes"]) != 2 or not fixed["state_unchanged"]
            or len({r["inputs"] for r in fixed["passes"]+default["passes"]}) != 1
            or len({r["logits"] for r in fixed["passes"]}) != 1
            or len({r["bits"] for r in default["passes"]}) < 2):
        raise ValueError("诊断凭据错误")


def replay_required(record, row):
    delta = record["val"]["correct"] - validation_count(row["val_score"])
    if abs(delta) > 1:
        raise ValueError("首测差异超过一张，保持隔离")
    return delta != 0


def check_replay(record, row, event, probe_hash, commit):
    if not replay_required(record, row):
        if event is not None:
            raise ValueError("不应触发补核")
        return
    if (event is None or event["mode"] != "original" or event["probe"] != probe_hash
            or not event["state_unchanged"] or event["commit"] != (
                DIAGNOSTIC if record["key"] == FIRST else commit)
            or any(event[k] != record[k] for k in ("key", "card", "last_sha256", "weights_sha256"))):
        raise ValueError("固定复测未完成或来源不符")
    expected = validation_count(row["val_score"])
    seq = event["passes"]
    if (len(seq) != PASSES or len({s["inputs"] for s in seq}) != 1
            or not any(s["correct"] == expected for s in seq)
            or len({s["logits"] for s in seq}) < 2):
        raise ValueError("固定复测条件不满足，禁止追加或替换")
    for i, item in enumerate(seq, 1):
        if (item["index"] != i or not 0 <= item["max_change"] < math.inf
                or abs(item["correct"]-expected) > 1
                or int(unpack_bits(item["bits"]).sum()) != item["correct"]
                or not all(re.fullmatch("[0-9a-f]{64}", item[k]) for k in ("inputs", "logits"))):
            raise ValueError("复测范围或结果不符，禁止追加")


def fingerprints(batch, state):
    for name in ("x", "y", "edge_index", "ptr", "batch"):
        t = getattr(batch, name)
        state.update(str((name, tuple(t.shape), t.dtype)).encode())
        state.update(t.contiguous().numpy().tobytes())


@torch.no_grad()
def repeat(model, case, val, device, count=PASSES):
    if len(val) != SIZES["val"]:
        raise ValueError("只复核验证图")
    model.eval()
    records = []
    first = None
    for i in range(count):
        hasher, preds, hits = hashlib.sha256(), [], []
        for batch in make_loader(val, case.config().batch_size, pin=device.type == "cuda"):
            fingerprints(batch, hasher)
            batch = batch.to(device, non_blocking=True)
            output = model(batch)
            preds.append(output)
            hits.append(output.argmax(-1) == batch.y.reshape(-1))
        logits = torch.cat(preds).cpu().numpy()
        if not np.isfinite(logits).all():
            raise ValueError("非有限输出")
        if first is None:
            first = logits
        bits = torch.cat(hits).cpu().numpy()
        records.append(dict(index=i+1, inputs=hasher.hexdigest(),
                            logits=hashlib.sha256(logits.tobytes()).hexdigest(),
                            max_change=float(np.abs(logits-first).max()),
                            bits=packed_bits(bits), correct=int(bits.sum())))
    return records
