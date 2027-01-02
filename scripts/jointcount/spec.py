"""05f 固定编号、题目和实验边界。"""
from __future__ import annotations

from itertools import product
import os
from pathlib import Path
import pwd
import subprocess

from synrace.common import NEURAL, TRAD, check, digest, encode, fetch, filehash, private, record

LOCK = "a921dbf002595e65433f79ccb5cd97512ad4311f"
PROTOCOL = Path("tasks/05f-joint-counts.md")
TASKS = ("C1", "F1", "C2", "C3")
HELD = ("same", "larger", "capacity")
SPLITS = {"train": 1024, "valid": 256, **dict.fromkeys(HELD, 256)}
CLASSIC = TRAD+("joint",)
ALL = NEURAL+CLASSIC
GROUPS = tuple(product(TASKS, range(9)))
BAGS = tuple(f"{t}-{b}" for t, b in GROUPS)
STRATA = tuple(product((1, 2), (0, 1)))


def seed(task, bag):
    check((task, bag) in GROUPS, "unregistered bag")
    return 560200+1000*TASKS.index(task)+10*bag


def capacity(split):
    return tuple(range(8, 12) if split == "capacity" else range(4, 8))


def sizes(split):
    return (22, 24, 26) if split == "larger" else (14, 16, 18)


def checkin():
    personal = Path("/mnt/lab/users")/pwd.getpwuid(os.getuid()).pw_name
    root = personal/"gnntosnn-05f"
    check(root == root.resolve(strict=True) and root.stat().st_uid == os.getuid()
          and root.stat().st_mode & 0o777 == 0o700, "private root")
    version = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    check(Path.cwd() == Path.home()/"code/gnntosnn-05f"/version and
          not subprocess.check_output(["git", "status", "--porcelain"]), "wrong checkout")
    subprocess.run(["git", "diff", "--exit-code", LOCK, "HEAD", "--", str(PROTOCOL),
                    "scripts/synrace", "scripts/authorgin", "scripts/countgin"], check=True)
    check(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and
          all(os.environ.get(k+"_NUM_THREADS") == "1" for k in ("OMP", "OPENBLAS", "MKL")),
          "only CPU with one thread per fit")
    return root, version


def verify(root, name):
    item = fetch(root/(name+".json"))
    check(item["sha"] == digest(encode(item["data"])), "receipt mismatch: "+name)
    return item["data"]


def seal(root, name, data):
    return record(root/(name+".json"), dict(sha=digest(encode(data)), data=data))


def input_lock(root):
    for task, split in product(TASKS, HELD):
        for name in ("graphs", "key"):
            private(root/"blind"/f"{task}-{split}-{name}.json", 0)


def hashes():
    return {str(f): filehash(f) for pattern in ("jointcount/*.py", "synrace/*.py",
                                               "authorgin/operators.py", "countgin/network.py")
            for f in sorted(Path("scripts").glob(pattern))} | {str(PROTOCOL): filehash(PROTOCOL)}
