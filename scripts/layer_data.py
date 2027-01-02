"""04p 只访问原始训练和验证图，核对每张输入后存为服务器本地的批量格式。"""
import os
from pathlib import Path
import subprocess
import sys

import torch
from torch_geometric.data import InMemoryDataset

from direct_export import read
from direct_guard import personal_dir, write_record
from gin_dose_data import checked, parity
from gin_fair import EVIDENCE, INPUT_SHA
from gin_inputs import packed
from gin_noise import require
from gin_noise_sources import lf
from gnn2snn.teachers.state import atomic_save, revision, sha256, versions
from layer_heads import LOCK, PLAN, SEEDS, TAGS, initial


def project():
    base = personal_dir()/"gnntosnn-04p"
    require(base.resolve(strict=True) == base and base.stat().st_uid == os.getuid()
            and base.stat().st_mode & 0o777 == 0o700, "私人目录错误")
    return base


def source():
    head = revision()
    require(Path.cwd() == Path.home()/"code/gnntosnn-04p"/head and
            not subprocess.check_output(["git", "status", "--porcelain"]), "执行检出有变动")
    subprocess.run(["git", "diff", "--exit-code", LOCK, "HEAD", "--", str(PLAN),
                    "configs/cifar10-sp", "src", str(EVIDENCE)], check=True)
    require(lf(EVIDENCE) == INPUT_SHA and versions() == read(EVIDENCE)["versions"],
            "原环境或输入登记变化")
    return head


def prepare():
    base, head = project(), source()
    records = read(EVIDENCE)["splits"]
    dest = base/"data"
    dest.mkdir(mode=0o700)
    data = {}
    for split, count in (("train", 45000), ("val", 5000)):
        expect, = {s["file"] for s in records if s["split"] == split}
        raw = personal_dir()/"cache/gnntosnn-stage0/graphs/CIFAR10/processed"/(split+"_data.pt")
        require(raw.resolve(strict=True) == raw and sha256(raw) == expect, "输入摘要不符")
        ds = InMemoryDataset()
        ds.load(str(raw))
        current = packed(ds)
        require(len(current) == count, "样本总数不符")
        fingerprint = parity(ds, torch.arange(count), current)
        path = dest/(split+".pt")
        atomic_save(vars(current), path)
        path.chmod(0o400)
        data[split] = dict(source=expect, count=count, input=fingerprint, file=sha256(path),
                           nodes=len(current.x), edges=current.edge.size(1))
        print(split, count, fingerprint, flush=True)
        del ds, current
    items = {k: v for s in SEEDS for k, v in initial(s).items()}
    require(len(items) == 184, "清单数量")
    write_record(base/"registration.json", dict(commit=head, plan=lf(PLAN), tags=list(TAGS),
                 seeds=list(SEEDS), initial=items, data=data, versions=versions(), teacher=None))
    print("registered", head, len(items))


def load():
    base, head = project(), source()
    reg = read(base/"registration.json")
    require(reg["commit"] == head and reg["plan"] == lf(PLAN) and reg["versions"] == versions()
            and reg["tags"] == list(TAGS) and reg["seeds"] == list(SEEDS), "登记变化")
    return reg, tuple(checked(base/"data"/(split+".pt"), reg["data"][split])
                      for split in ("train", "val"))


if __name__ == "__main__":
    require(sys.argv[1:] == ["prepare"], "需要明确准备指令")
    prepare()
