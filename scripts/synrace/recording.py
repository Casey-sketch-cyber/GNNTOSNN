"""保护运行现场，并把已审版本、预检回执和各阶段的清单相连。"""
import importlib.metadata
import os
from pathlib import Path
import platform
import stat
import sys

from .common import ROOT, check, date, digest, encode, fetch, filehash, record

SPEC = "d4959964a9614bc4ded49dbd150b1eea7c80ac55"
PROBE = "1ed5364c0a5cd0f6a59f9ee1c852b7993b6a4ea1"
DIST = {"numpy": "2.5.5", "scipy": "1.18.1", "torch": "2.10.0",
        "torch-geometric": "2.8.1", "scikit-learn": "1.8.0", "lightgbm": "4.6.0",
        "threadpoolctl": "3.6.0", "joblib": "1.5.3"}


def location():
    s, d = Path(os.environ["S"]), Path(os.environ["D"])
    person = Path("/mnt/lab/users")/os.environ["USER"]
    check(s == person/"gnntosnn-05e" and d == person/"gnntosnn-05d"/"batch1"/"corpus"
          and s == s.resolve() and d == d.resolve(), "server path mismatch")
    rev = os.environ["REV"]
    check(ROOT == Path.home()/"code"/"gnntosnn-05e"/("c-"+rev) and
          Path.cwd() == ROOT and len(rev) == 40, "wrong revision")
    for p in (s, s/"probes", s/"tmp", person, ROOT, d, d/"protected"):
        check(p.stat().st_uid == os.getuid() and stat.S_IMODE(p.stat().st_mode) == 0o700
              and p == p.resolve(), "private directory")
    check(platform.system() == "Linux" and platform.python_version() == "3.12.16" and
          sys.dont_write_bytecode and os.environ["CUDA_VISIBLE_DEVICES"] == "" and
          all(os.environ[name] == "1" for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS",
              "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS")), "process configuration")
    check(all(importlib.metadata.version(k) == v for k, v in DIST.items()), "version drift")
    check(os.statvfs(s).f_bavail * os.statvfs(s).f_frsize > 15_000_000_000,
          "space")
    return s, d, rev


def sources():
    files = sorted(p for p in ROOT.rglob("*") if p.is_file())
    return {str(p.relative_to(ROOT)): filehash(p) for p in files}


def probes(s, names):
    out = {}
    for key, sha in names.items():
        p = s/"probes"/key/"receipt.json"
        result = fetch(p, sha)
        check(result["success"] and not result["formal_data"], "probe")
        out[key] = result
    return out


def stamp(stage, rev):
    return dict(stage=stage, code=rev, spec=SPEC, started=date(), dependencies=DIST,
                python=platform.python_version(), teacher=None, sources=sources())


def slot(s, name):
    return s/"run1"/(name+".json")


def check_record(s, name, expected):
    doc = fetch(slot(s, name), expected)
    check(doc["stage"] == name and doc["spec"] == SPEC and doc["complete"], "phase receipt")
    here = sources()
    for key, sha in doc["sources"].items():
        if key.startswith("scripts/"):
            check(here.get(key) == sha, "code changed: "+key)
    return doc


def finish(s, obj):
    obj.update(finished=date(), complete=True)
    h = record(slot(s, obj["stage"]), obj)
    print("verified", obj["stage"], h, flush=True)
    return h
