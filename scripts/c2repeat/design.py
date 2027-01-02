"""每个编号各有训练、验证和评估图。批号 8 也保持小样本预算。"""
from importlib.metadata import version
from itertools import product
from pathlib import Path
import subprocess

from jointcount.spec import ALL, CLASSIC, checkin, hashes as previous, seal, verify
from synrace.common import (GRID, NEURAL, check, digest, encode, fetch, filehash, private, record)

LOCK = "d2a702243b54de831f4aada0a7aed47f62fc30bd"
PLAN = Path("tasks/05h-repeat-c2.md")
SIGNATURE = "b6405f4896522c0f3a1ef841122ca8213e88a4edf95b9b2a69bffcb3b691146b"
BATCHES = tuple(range(64))
SIZES = {"train": 64, "valid": 16, "same": 256}


def locate(create=False):
    base, head = checkin()
    subprocess.run(["git", "diff", "--exit-code", LOCK, head, "--", str(PLAN),
                    "scripts/jointcount", "scripts/synrace", "scripts/authorgin/operators.py",
                    "scripts/countgin/network.py"], check=True)
    root = base/"c2-repeat"
    if create:
        root.mkdir(mode=0o700)
    check(root.exists() and root == root.resolve() and root.stat().st_mode & 0o777 == 0o700
          and root.stat().st_uid == base.stat().st_uid, "separate private root")
    return root, head


def sources():
    return previous() | {str(p): filehash(p) for p in [PLAN, *Path("scripts/c2repeat").glob("*.py")]}


def environment():
    return {k: version(k) for k in ("torch", "numpy", "scipy", "scikit-learn", "lightgbm")}


def validate_origin(root, stage):
    row = verify(root, stage)
    files = sources()
    check(all(files[p] == h for p, h in row["source"].items())
          and environment() == row["versions"], "sources or dependency versions changed")
    if stage != "prepared":
        check(row["input"] == filehash(root/"prepared.json"), "prepared source")
    return row


def base_seed(b):
    check(type(b) is int and b in BATCHES, "batch range")
    return 581000+10*b


def run_seed(key):
    b, a, r = key
    check((a in CLASSIC and r == "fixed") or
          (a in NEURAL and r in [*(f"s{j}" for j in range(8)), "c0", "c1"]), "run")
    return base_seed(b)+(1+int(r[-1]) if r.startswith("c") else 0)


def uid(key):
    run_seed(key)
    return "/".join(map(str, key))


def where(root, key):
    b, a, r = key
    run_seed(key)
    return root/"models"/str(b)/a/(r+(".pt" if a in NEURAL else ".pkl"))


def jobs(stage):
    kinds = ("pna", "gat", "gineps", "sage", "gin0", "gcn")
    check(stage in ("screen", "confirm", "predict"), "bad stage")
    if stage != "confirm":
        for a, b in product(CLASSIC, BATCHES):
            yield b, a, "fixed"
    screen = stage == "screen"
    for i, b, a in product(range(8 if screen else 2), BATCHES, kinds):
        yield b, a, ("s" if screen else "c")+str(i)


def locked(root):
    check(len(list((root/"blind").glob("*.json"))) == 2*len(BATCHES), "blind count")
    for b, kind in product(BATCHES, ("graphs", "key")):
        private(root/"blind"/f"{b}-{kind}.json", 0)


def data_paths(root, b):
    return [root/"bags"/f"{b}-{split}.json" for split in ("train", "valid")]


def read_bag(root, meta, b):
    base_seed(b)
    result = []
    for name, path in zip(("train", "valid"), data_paths(root, b), strict=True):
        graphs, y = fetch(path, meta["batches"][str(b)]["files"][name])
        check(len(graphs) == len(y) == 2*sum(y) == 2*SIZES[name] and
              all(type(z) is int and z in (0, 1) for z in y), "inputs")
        result.append((graphs, y))
    return result
