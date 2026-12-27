"""独立进程级合成演练。只能从此程序创建的临时目录工作，不能在研究目录使用。"""
import json
import os
import sys
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

from countgin import audit, fit, isolation, learn, schedule
from countgin.base import DATA, FOLDS, code_version, digest, load_json, need, record, save_pack
from countgin.synthetic import synthetic

PACKAGES = {"numpy": "2.5.5", "scipy": "1.18.1", "scikit-learn": "1.8.0",
            "joblib": "1.5.3", "threadpoolctl": "3.6.0", "lightgbm": "4.6.0"}


def fake(s):
    for label in ("organize", "private", "reports"):
        (s/label).mkdir()
    protected = {}
    test_files = {}
    for key in DATA:
        d = s/"organize"/key
        d.mkdir()
        for fold in FOLDS:
            for role in "HY":
                p = d/f"{role}{fold}.npz"
                save_pack(p, {"dummy": np.arange(4)}, True)
                protected[f"{key}/{p.name}"] = isolation.metadata(p)
            if key == "rb" and fold < 2:
                for role, n in (("T", 80), ("V", 10)):
                    pack = synthetic("rb", n, 10, 5310+fold+n)
                    pack["y"] = np.arange(n, dtype=np.int32) % 2
                    name = f"{role}{fold}.npz"
                    test_files[name] = save_pack(d/name, pack)
    record(s/"private/closed.json", {"seal": protected})
    sample = {"split": {"fold_classes": [[5, 5]]*10}, "files": test_files}
    record(s/"organize/manifest.json", {"datasets": {"rb": sample}, "version": "demo",
                                       "packages": PACKAGES})
    (s/".synthetic").touch()


def demo(s):
    need(s.parent == Path(os.environ["TMPDIR"]).resolve() and s.name.startswith("demo05b-")
         and (s/".synthetic").is_file() and not (s/"raw").exists(), "只允许合成演练")
    meta = load_json(s/"organize/manifest.json")
    need(meta["version"] == "demo" and set(meta["datasets"]) == {"rb"}, "仅合成清单")
    document = digest(s/"organize/manifest.json")
    sealed = digest(s/"private/closed.json")
    for m in (isolation, audit, fit):
        m.MANIFEST, m.CLOSED = document, sealed
    audit.DATA, audit.FOLDS = ("rb",), (0, 1)
    audit.EPOCHS = 2
    learn.fit_net = partial(learn.fit_net, epochs=2)
    active = {k: v for k, v in schedule.assignment("fit").items() if v[0] == "rb" and v[1] < 2}
    if (s/".fail").exists():
        active = {"rb-0-cpu": active["rb-0-cpu"]}
    audit.assignment = fit.assignment = lambda _: active
    version = code_version()
    fit.guarded = lambda *_: (version, {"manifest": document, "closed": sealed, "prepare": "demo"})
    fit.schedule = lambda stage, root, _name, path, jobs: schedule.schedule(
        stage, root, "countgin_dry_fit", path, jobs)


def trial(fail):
    s = Path(tempfile.mkdtemp(prefix="demo05b-")).resolve()
    fake(s)
    if fail:
        (s/".fail").touch()
        (s/"organize/rb/T0.npz").chmod(0)  # 仅合成的 T0 使子进程预期失败。
    demo(s)
    try:
        fit.main(s)
    except ValueError as error:
        need(fail and "任务失败" in str(error), "非预期合成故障")
        need((s/"private/fit01/STOP").is_file() and not (s/"reports/fitted.json").exists()
             and not (s/"private/fit01/freeze.json").exists(), "故障后写出冻结")
        text = (s/"private/fit01/rb-0-cpu.log").read_text()
        need("输入未放行" in text, "非预期子进程错误")
    else:
        t = load_json(s/"reports/fitted.json")
        need(not fail and t["totals"]["rb"] ==
             {"net_screen": 120, "net_final": 90, "classic": 48, "models": 102}, "演练计数")
    print(json.dumps({"deliberate_failure": fail, "passed": True, "sealed": len(isolation.seal_state(s))}))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        path = Path(sys.argv[1]).resolve()
        demo(path)
        fit.worker(path, sys.argv[2])
    else:
        trial(True)
        trial(False)
