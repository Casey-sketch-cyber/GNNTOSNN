"""05b 的固定编号、文件校验及一次性写入。"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PROTOCOL = "886cdac5022e9218fe509a5a39fa80ddf710fb59"
DATA = {
    "rb": ("REDDIT-BINARY", 2000, 2, 400,
           "982dc64ddade42a6365ba9c93f5080d0b9d315df0df492b57fd9fbb7e40dbe16"),
    "r5": ("REDDIT-MULTI-5K", 4999, 5, 500,
           "68587783c33d54dd6107a1fc101594fd2b9d1af4e99cafe733636f383ae0c8ee"),
    "n1": ("NCI1", 4110, 2, 30,
           "10e1458f3bd9224f14e6d7627e74dcfd13e48d376d73935e7bd2900590ef1d82"),
}
FOLDS = tuple(range(10))
# 0、1、2、3、4、5–7、8–15、…、512–1023、≥1024
CUTS = np.array([1, 2, 3, 4, 5, 8, 16, 32, 64, 128, 256, 512, 1024])
BINS = len(CUTS) + 1
TAGS = 64


def need(ok, message):
    if not ok:
        raise ValueError(message)


def stamp():
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def digest(path):
    with Path(path).open("rb") as fp:
        return hashlib.file_digest(fp, "sha256").hexdigest()


def fingerprint(*arrays):
    obj = hashlib.sha256()
    for a in arrays:
        obj.update(str((a.shape, a.dtype.str)).encode("ascii"))
        obj.update(np.ascontiguousarray(a).tobytes())
    return obj.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf8")


def record(path, value):
    with Path(path).open("xb") as fp:
        fp.write(canonical(value)+b"\n")
        fp.flush()
        os.fsync(fp.fileno())
    return digest(path)


def check(path, expected):
    path = Path(path)
    need(path.is_file() and not path.is_symlink() and digest(path) == expected,
         "文件不完整或来源不符 "+path.name)
    return path


def load_json(path, expected=None):
    if expected:
        check(path, expected)
    return json.loads(Path(path).read_bytes())


def code_version():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    need(not git("status", "--porcelain"), "工作树必须干净")
    git("merge-base", "--is-ancestor", PROTOCOL, "HEAD")
    return git("rev-parse", "HEAD")


def guarded(stage, approval, sources):
    """审批表锁上游提交和全部可执行源码，提交审批表本身不自引用。"""
    doc = load_json(ROOT/"tasks"/approval)
    need(doc["stage"] == stage and doc["protocol"] == PROTOCOL and
         doc["approved"] == ["Codex", "Claude Opus 5.6", "Gemini 4 Neon"], "范围未核准")
    head = code_version()
    need(doc["version"] == subprocess.check_output(
        ["git", "rev-parse", "HEAD^"], cwd=ROOT, text=True).strip(), "非批准提交的直接后继")
    changed = subprocess.check_output(
        ["git", "diff", "--name-only", doc["version"], head], cwd=ROOT, text=True).splitlines()
    need(changed == ["tasks/"+approval], "审批后还有代码变动")
    need(all(p.is_file() and not p.is_symlink() for p in sources), "缺实现")
    return head, doc


def save_pack(path, pack, sealed=False):
    with path.open("xb") as fp:
        np.savez(fp, **pack)
    result = digest(path)
    path.chmod(0 if sealed else 0o400)
    return result


def read_pack(path, expected):
    with np.load(check(path, expected), allow_pickle=False) as src:
        return {k: src[k] for k in src.files}
