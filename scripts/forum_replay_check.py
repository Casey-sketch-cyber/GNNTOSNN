"""05a 正例测试。只接受一个新的临时目录和三份只读复算程序，不读取研究数据。"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from forum_archive import require, save, sha
from forum_metrics import END, FIXED, ORDER, score_all


def case(base, primary, graders):
    """两组均通过但 GIN-mean 追平，或四图通过但强表格也追平。"""
    out = base/primary
    out.mkdir(mode=0o700)
    weeks = np.repeat(np.arange(12, dtype=np.int16), 64)
    count = 1 if primary == "balanced" else 3
    y = (np.arange(len(weeks)) % 8 < count).astype(np.uint8)
    same = "ginmean" if primary == "balanced" else "full"
    panel = {}
    for name in ORDER:
        members = []
        for _ in range(1 if name in FIXED else 8):
            if name in ("gin", same):
                pred = np.where(y, .9, .1)
            else:
                pred = np.full(len(y), count/8)
            members.append((pred, END if name == "constant" else .5))
        panel[name] = members
    report, weekly = score_all(y, weeks, panel, primary)
    save(out/"weekly.json", weekly)
    report["weekly"] = sha(out/"weekly.json")
    save(out/"results.json", report)
    for item in (report["main"], report["sensitivity"]):
        require(item["graph"] and item["all_rivals"] == (same == "ginmean"), "合成判定异常")
        require(all((row["passed"] == (name != same)) for name, values in item["contrasts"].items()
                    for row in values.values()), "合成单项异常")
    replies = {}
    for person, script in graders.items():
        doc = json.loads(subprocess.check_output([sys.executable, "-I", "-B", str(script), str(out)]))
        if person == "codex":
            require(doc["main"]["matched"] and doc["sensitivity"]["matched"], "周汇总双口径不匹配")
        else:
            require(doc["ok"] and doc["draws"] == 50000 and doc["primary"] == primary, "交叉核对错误")
        if person == "opus":
            require(doc["constant_is_flat"], "常数判定错误")
        replies[person] = dict(script=sha(script), passed=True)
    return dict(primary=primary, n=len(y), positive=int(y.sum()), graph=report["main"]["graph"],
                all_rivals=report["main"]["all_rivals"], matched_gin=same, flat_constant=True,
                reports=replies, weekly=report["weekly"], result=sha(out/"results.json"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    for name in ("codex", "opus", "gemini"):
        ap.add_argument("--"+name, required=True, type=Path)
    args = ap.parse_args()
    require(args.out.resolve() == args.out and args.out.parent == Path(os.environ["TMPDIR"])
            and args.out.name.startswith("toy-") and not args.out.exists(), "仅用新的合成目录")
    args.out.mkdir(mode=0o700)
    helpers = dict(codex=args.codex, opus=args.opus, gemini=args.gemini)
    print(json.dumps([case(args.out, key, helpers) for key in ("balanced", "accuracy")], sort_keys=True))
