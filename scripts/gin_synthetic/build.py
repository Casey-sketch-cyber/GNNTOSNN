"""05d 数据入口。指定新的私有输出目录，不接触旧实验。"""
import argparse
import datetime
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
import platform
import re
import stat
import sys
from tempfile import TemporaryDirectory
import time
import unittest

from .audit import audit
from .construct import controls, main_pairs, shuffled, templates
from .verify import require

SPEC = "d77f79e487997291d12f2412f97fe07e1ae43f49"
SEED = 5401
SPLITS = {
    "train": (1024, (14, 16, 18)),
    "validation": (256, (14, 16, 18)),
    "held": (256, (14, 16, 18)),
    "large": (256, (22, 24, 26)),
}
# 测试中心数与正式的所有分区完全隔离。
TRIAL = {"train": (8, (20,)), "validation": (8, (20,)),
         "held": (8, (20,)), "large": (8, (28,))}
TRIAL_SEED = 905401


def dump(path, value):
    with path.open("x", encoding="utf-8") as dst:
        json.dump(value, dst, sort_keys=True, ensure_ascii=False, indent=2, allow_nan=False)
        dst.write("\n")


def write_part(directory, manifest, pairs, seed, task, split):
    groups = shuffled(pairs, seed, task, split)
    for kind, records in zip(("graphs", "labels", "pairs"), groups, strict=True):
        name = f"{task}_{split}.{kind}.jsonl"
        digest = hashlib.sha256()
        with (directory / name).open("xb") as fp:
            for record in records:
                raw = (json.dumps(record, separators=(",", ":")) + "\n").encode("ascii")
                fp.write(raw)
                digest.update(raw)
        manifest[name] = digest.hexdigest()


def generate(directory, splits, seed):
    directory.mkdir(mode=0o700)
    manifest = {}
    used_groups, used_rings = set(), set()
    for split, (n, sizes) in splits.items():
        for kind in ("M", "R", "B"):
            pool = used_rings if kind == "B" else used_groups
            tables = templates(kind, split, n, sizes, seed, pool)
            for task in (("B2", "B3") if kind == "B" else (kind,)):
                pairs = main_pairs(task, split, tables, seed)
                write_part(directory, manifest, pairs, seed, task, split)
    write_part(directory, manifest, controls(seed), seed, "regular", "boundary")
    return manifest


def seal(directory):
    for file in directory.iterdir():
        require(file.is_file() and not file.is_symlink(), "unexpected file before sealing")
        private = (file.name.endswith(".pairs.jsonl") or
                   file.name.split(".", 1)[0].split("_")[1] in ("held", "large", "boundary"))
        file.chmod(0 if private else 0o400)
    return dict(Counter(format(stat.S_IMODE(p.stat().st_mode), "03o")
                        for p in directory.iterdir()))


def check_environment(path):
    require(sys.platform == "linux" and sys.version_info[:2] == (3, 12), "wrong environment")
    require(os.environ.get("CUDA_VISIBLE_DEVICES") == "", "GPU must be hidden")
    require(os.environ.get("OMP_NUM_THREADS") == "1", "single thread only")
    require(path.is_absolute() and path.resolve() == path and not path.exists(), "new path only")
    require(path.parent.stat().st_uid == os.getuid() and
            stat.S_IMODE(path.parent.stat().st_mode) == 0o700, "private parent required")
    os.umask(0o077)


def inputs():
    return {str(f): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted([Path("tasks/05d-gin-synthetic.md"),
                             Path("tests/test_gin_synthetic.py"),
                             *Path("scripts/gin_synthetic").glob("*.py")])}


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("stage", choices=("smoke", "build"))
    cli.add_argument("output", type=Path)
    cli.add_argument("--commit", required=True)
    args = cli.parse_args()
    path = args.output
    check_environment(path)
    require(re.fullmatch("[a-f0-9]{40}", args.commit), "commit")
    start = time.monotonic()
    report = dict(spec=SPEC, code=args.commit, sources=inputs(), stage=args.stage,
                  python=platform.python_version(), device="CPU", threads=1,
                  weights=None, trained_models=0,
                  utc=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"))
    if args.stage == "smoke":
        require(path.name == "smoke", "test path")
        path.mkdir(mode=0o700)
        with TemporaryDirectory(dir=path) as scratch:
            os.environ["TMPDIR"] = scratch
            suite = unittest.defaultTestLoader.discover("tests", pattern="test_gin_synthetic.py")
            result = unittest.TextTestRunner(verbosity=2).run(suite)
            require(result.testsRun > 0 and not result.skipped and result.wasSuccessful(),
                    "test failure")
        report.update(tests=result.testsRun, seed=TRIAL_SEED, partitions=TRIAL)
    else:
        require(path.name == "corpus", "build path")
        smoke = json.loads((path.parent / "smoke" / "report.json").read_text("utf-8"))
        for field in ("code", "spec", "sources", "python"):
            require(smoke[field] == report[field], "test and build mismatch")
        require(smoke["stage"] == "smoke" and smoke["tests"] > 0, "missing smoke test")
        path.mkdir(mode=0o700)
        directory = path / "protected"
        try:
            files = generate(directory, SPLITS, SEED)
            verified = audit(directory, files, SPLITS, SEED)
        finally:
            if directory.is_dir():
                modes = seal(directory)
        require(modes == {"000": 35, "400": 16}, "protection modes")
        report.update(seed=SEED, files=files, checks=verified, permissions=modes, splits=SPLITS,
                      total_main_graphs=8 * sum(v[0] for v in SPLITS.values()),
                      smoke_sha256=hashlib.sha256((path.parent / "smoke" / "report.json")
                                                  .read_bytes()).hexdigest())
    report["elapsed_seconds"] = round(time.monotonic() - start, 3)
    dump(path / "report.json", report)
    (path / "report.json").chmod(0o400)
    print(args.stage, "verified", report["elapsed_seconds"], "seconds")


if __name__ == "__main__":
    main()
