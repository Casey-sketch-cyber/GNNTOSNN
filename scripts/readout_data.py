"""仅一次从历史 F 分出 R、W，预检不打开任何真实图。"""
import os
from pathlib import Path

import numpy as np
import torch

import direct_guard as guard
from direct_export import read
from gin_dose_data import checked
from gin_noise import require
from gin_noise_sources import lf
from gnn2snn.teachers.state import sha256
from if_scale_data import OLD, partition, previous

NEW = "gnntosnn-04o"
SPLIT = 47027
OLD_REG = Path("results/if-scale/records/registration.json")
OLD_SHA = "492cfc8f0eba4641d55f35e651c92b26b00b6e17ffa14a65d4098ac40f3a99f5"


def sources():
    require(lf(OLD_REG) == OLD_SHA, "04n 登记不符")
    f, v = read(OLD_REG)["data"]["splits"]["F"], previous()["V"]
    require(f["count"] == 35000 and v["count"] == 5000, "旧划分有误")
    return f, v


def indices(y, per_class=500, seed=SPLIT):
    labels = y.reshape(-1).cpu().numpy()
    require(labels.dtype.kind in "iu" and set(labels.tolist()) == set(range(10)), "训练类别不符")
    rng = np.random.Generator(np.random.PCG64(seed))
    mask = np.zeros(len(labels), dtype=bool)
    for label in range(10):
        ids = np.flatnonzero(labels == label)
        require(len(ids) > per_class > 0, "该类不够留出")
        rng.shuffle(ids)
        mask[ids[:per_class]] = True
    fit, held = [torch.from_numpy(np.flatnonzero(m)).long() for m in (~mask, mask)]
    require(len(held) == 10*per_class and torch.equal(torch.cat((fit, held)).sort().values,
                                                  torch.arange(len(labels))), "分图错误")
    return fit, held


def safe(path, mode):
    require(path.resolve(strict=True) == path and path.stat().st_uid == os.getuid()
            and path.stat().st_mode & 0o777 == mode, "目录或数据访问权限异常")
    return path


def prepare(root):
    prior, val = sources()
    path = safe(guard.personal_dir()/"gnntosnn-04n/data/F.pt", 0o400)
    source = checked(path, prior)
    dest = root.parent/"data"
    dest.mkdir(mode=0o700, exist_ok=False)
    r, w = indices(source.y)
    parts = {"R": partition(source, r, dest/"R.pt")}
    hold = dest/"W.pt"
    try:
        parts["W"] = partition(source, w, hold)
    finally:
        if hold.exists():
            hold.chmod(0)
    safe(hold, 0)
    require(sha256(path) == prior["file"] and parts["R"]["count"] == 30000
            and parts["W"]["count"] == 5000, "输入或分割有误")
    return dict(seed=SPLIT, previous=OLD_SHA, source=prior["file"], splits=dict(parts, V=val))


def sealed(root):
    safe(root.parent/"data", 0o700)
    require(all(not (root/k).exists() for k in ("release.json", "opened", "holdout", "seal.json")),
            "W 已开启")
    return safe(root.parent/"data/W.pt", 0)


def development(root, reg):
    sealed(root)
    parts = reg["data"]["splits"]
    return (checked(safe(root.parent/"data/R.pt", 0o400), parts["R"]),
            checked(safe(guard.personal_dir()/OLD/"data/V.pt", 0o400), parts["V"]))
