"""05e 固定参数、按原始字节核对的文件读写及模型输入边界。"""
from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
import stat
import sys

ROOT = Path(__file__).resolve().parents[2]
DATA_SHA = "e38fe43f1847532a9967bd721b71209f2ed3164e6be6cb62c688131021beaf0e"
TASKS = ("M", "R", "B2", "B3")
SPLITS = ("held", "large")
NEURAL = ("gin0", "gineps", "gcn", "sage", "gat", "pna")
TRAD = ("wl", "svm", "tree")
ALL = NEURAL + TRAD
RIVALS = ALL[2:]
UNITS = NEURAL + ("classic",)
GROUPS = tuple(product(TASKS, range(9)))
GRID = tuple(product((False, True), ("sum", "mean"), ("A", "B")))
CS = (.01, .1, 1., 10., 100., 1000., 10000.)


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def date():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def base_seed(task, bag):
    check((task, bag) in GROUPS, "invalid training package")
    return 550100 + 1000 * TASKS.index(task) + 10 * bag


def label(task, bag):
    check((task, bag) in GROUPS, "package")
    return f"{task}-{bag}"


def count(bag):
    return 5 if bag == 8 else 2


def eligible(task, alg, idx):
    return not (task in ("B2", "B3") and alg in ("sage", "gat") and not GRID[idx][0])


def schedule(bag):
    # 批大小、每个验证点的步数、最多验证点数
    return (64, 64, 80) if bag == 8 else (32, 24, 48)


def private(path, mode):
    info = path.lstat()
    check(stat.S_ISREG(info.st_mode) and info.st_uid == os.getuid() and info.st_nlink == 1
          and stat.S_IMODE(info.st_mode) == mode and path == path.resolve(),
          "unsafe file or protection mode: " + path.name)


def digest(raw):
    return sha256(raw).hexdigest()


def filehash(path):
    h = sha256()
    with path.open("rb") as f:
        for buf in iter(lambda: f.read(1 << 20), b""):
            h.update(buf)
    return h.hexdigest()


def encode(data):
    return (json.dumps(data, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                       allow_nan=False) + "\n").encode()


def write(path, raw, mode=0o400):
    with path.open("xb") as fp:
        fp.write(raw)
        fp.flush()
        os.fsync(fp.fileno())
    path.chmod(mode)
    return digest(raw)


def record(path, obj, mode=0o400):
    return write(path, encode(obj), mode)


def read(path, expected=None):
    private(path, 0o400)
    b = path.read_bytes()
    if expected is not None:
        check(digest(b) == expected, "file hash: " + path.name)
    return b


def fetch(path, expected=None):
    return json.loads(read(path, expected))


def labelset(rows):
    graphs, truth = zip(*rows, strict=True)
    check(all(type(y) is int and y in (0, 1) for y in truth), "invalid labels")
    check(sum(truth)*2 == len(truth), "unbalanced")
    return list(graphs), list(truth)


def allow_only(source, work, permitted):
    """子进程只读所分配包或盲图。限制同一工作区内的读写，原始库一律不许打开。"""
    roots = (str(source.resolve()), str(work.resolve()))
    choices = tuple(str(p.resolve()) for p in permitted)
    def beneath(s, p):
        return s == p or s.startswith(p + os.sep)
    def guard(event, args):
        if event != "open" or isinstance(args[0], int):
            return
        name = os.path.realpath(os.fsdecode(args[0]))
        if beneath(name, roots[0]) or (beneath(name, roots[1]) and
                                       not any(beneath(name, p) for p in choices)):
            raise PermissionError("private data isolation")
    sys.addaudithook(guard)
