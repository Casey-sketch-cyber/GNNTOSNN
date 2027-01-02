"""独立目录、只读绑定和候选清单。"""
from itertools import product
import os
from pathlib import Path
import subprocess

from jointcount.spec import ALL, CLASSIC, checkin, hashes
from synrace.common import GRID, NEURAL, check, count, filehash, private

LOCK = "d9569884883a0b6eec7a86d54b22db992c00ff19"
PLAN = Path("tasks/05g-branch-pairs.md")
CORRECTION = Path("tasks/05g-precision.md")
HELD = ("same", "larger", "swap")
SMALL = tuple(range(8))
BAGS = SMALL+(8,)
SPLITS = dict(train=1024, valid=256, **dict.fromkeys(HELD, 256))


def source():
    return hashes() | {str(f): filehash(f) for f in sorted(Path("scripts/branchpairs").glob("*.py"))
                       } | {str(p): filehash(p) for p in (PLAN, CORRECTION)}


def checked_root(create=False):
    base, head = checkin()
    subprocess.run(["git", "diff", "--exit-code", LOCK, head, "--", str(PLAN), str(CORRECTION),
                    "scripts/jointcount", "scripts/joint_witness.py"], check=True)
    root = base/"structure-v2"
    if create:
        root.mkdir(mode=0o700)
    check(root.resolve(strict=True) == root and root.stat().st_uid == os.getuid()
          and root.stat().st_mode & 0o777 == 0o700, "invalid study root")
    return root, head


def lock(root):
    for split, suffix in product(HELD, ("graphs", "key")):
        private(root/"blind"/f"{split}-{suffix}.json", 0)


def tasks(phase):
    check(phase in ("screen", "confirm"), "phase")
    if phase == "screen":
        for a in CLASSIC:
            for b in (8, *SMALL):
                yield b, a, "fixed"
    for b in (8, *SMALL):
        for i in range(8 if phase == "screen" else count(b)):
            for a in ("pna", "gat", "gineps", "sage", "gin0", "gcn"):
                yield b, a, ("s" if phase == "screen" else "c")+str(i)


def identifier(b, a, r):
    check(b in BAGS and a in ALL and
          (r in ([f"s{j}" for j in range(8)]+[f"c{j}" for j in range(count(b))])
           if a in NEURAL else r == "fixed"), "unregistered name")
    return f"D4-{b}/{a}/{r}"


def seed(b, run):
    return 570200+10*b+(int(run[1:])+1 if run[0] == "c" else 0)


def grids(alg):
    return [i for i in range(len(GRID)) if alg not in ("sage", "gat") or GRID[i][0]]


def choose(alg, rows):
    check(alg in NEURAL and [r["grid"] for r in rows] == list(range(8)), "grid incomplete")
    return min(grids(alg), key=lambda i: (-rows[i]["valid"], rows[i]["loss"], i))
