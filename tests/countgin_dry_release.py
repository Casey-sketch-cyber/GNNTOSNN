"""三库 30 折的全链路合成演练。所有替换局限于临时夹具，正式入口没有放行开关。"""
import json
import os
import sys
import tempfile
from functools import partial
from pathlib import Path

import numpy as np

from countgin import audit, fit, isolation, learn, predict, schedule, score
from countgin.base import DATA, FOLDS, code_version, digest, load_json, need, record
from countgin.prepare import partition
from countgin.synthetic import synthetic
from countgin_dry_fit import PACKAGES


def fake(s, cpu):
    for label in ("organize", "private", "reports"):
        (s/label).mkdir()
    protected, datasets = {}, {}
    for i, (key, (_, _, k, _, _)) in enumerate(DATA.items()):
        d = s/"organize"/key
        d.mkdir()
        n = 10
        graphs = synthetic(key, 10*n, 12, 5310+i)
        graphs.pop("y")
        y = np.arange(10*n, dtype=np.int32) % k
        folds = np.repeat(np.arange(10), n)
        g = np.arange(10*n, dtype=np.int32)
        g[1::n] = g[::n]
        files = partition(d, graphs, g, y, folds)
        for fold in FOLDS:
            for role in "HY":
                p = d/f"{role}{fold}.npz"
                protected[f"{key}/{p.name}"] = isolation.metadata(p)
        split = {"fold_classes": [[n//k]*k]*10, "fold_groups": [n-1]*10, "groups": 10*(n-1)}
        datasets[key] = {"files": files, "split": split}
    record(s/"private/closed.json", {"seal": protected})
    record(s/"organize/manifest.json", {"datasets": datasets, "version": "demo", "cpu": cpu,
                                       "packages": PACKAGES})
    (s/".synthetic").touch()


def demo(s):
    need(s.parent == Path(os.environ["TMPDIR"]).resolve() and s.name.startswith("fake05b-")
         and (s/".synthetic").is_file() and not (s/"raw").exists(), "只允许合成演练")
    meta = load_json(s/"organize/manifest.json")
    need(meta["version"] == "demo" and set(meta["datasets"]) == set(DATA), "仅合成清单")
    document = digest(s/"organize/manifest.json")
    closed = digest(s/"private/closed.json")
    for m in (isolation, audit, fit, predict, score):
        m.MANIFEST, m.CLOSED = document, closed
    audit.EPOCHS = 2
    learn.fit_net = partial(learn.fit_net, epochs=2)
    version = code_version()
    common = {"manifest": document, "closed": closed, "prepare": "demo",
              "fit": version, "predict": version}

    def approve(stage, *_):
        entries = dict(common)
        if stage != "fit2":
            p = s/"reports/fitted.json"
            entries.update(fitted=digest(p), freeze=load_json(p)["freeze"])
        if stage == "score":
            p = s/"reports/predicted.json"
            entries.update(predicted=digest(p), sealed=load_json(p)["sealed"])
        return version, entries

    def launch(stage, root, _name, path, jobs):
        schedule.schedule(stage, root, "countgin_dry_release", path, jobs)

    if meta["cpu"]:
        need(os.environ["CUDA_VISIBLE_DEVICES"] == "", "CPU 演练不可见显卡")

        def jobs(stage):
            return {u: (k, i, f, None) for u, (k, i, f, _) in schedule.assignment(stage).items()}

        audit.assignment = fit.assignment = predict.assignment = score.assignment = jobs
        fit.fit_family = partial(fit.fit_family, device="cpu")
        predict.once = partial(predict.once, device="cpu")
        fit.check_gpu = predict.check_gpu = lambda: []
        schedule.CPU_LANES = 2
    fit.guarded = predict.guarded = score.guarded = approve
    fit.schedule = predict.schedule = launch


def run(cpu):
    s = Path(tempfile.mkdtemp(prefix="fake05b-")).resolve()
    fake(s, cpu)
    demo(s)
    fit.main(s)
    fitted = load_json(s/"reports/fitted.json")
    need(len(isolation.seal_state(s)) == 60 and all(
        v == {"net_screen": 600, "net_final": 450, "classic": 240, "models": 510}
        for v in fitted["totals"].values()), "合成冻结总数")
    predict.main(s)
    predicted = load_json(s/"reports/predicted.json")
    need(len(isolation.seal_state(s, "Y")) == 30 and len(predicted["receipts"]) == 60
         and all(v == 510 for v in predicted["totals"].values()), "合成推理总数")
    score.main(s)
    stamp = load_json(s/"reports/scored.json")
    need(len(set(stamp["opened"])) == 30 and stamp["closed"], "计分标记")
    counts = load_json(s/"reports/counts.json", stamp["counts"])
    trials = load_json(s/"reports/trials.json", stamp["trials"])
    need(all(len(counts[k]) == 10 and len(trials[k]) == 1290 for k in DATA), "合成计分总数")
    need(all(isolation.metadata(p)[3] == 0 for p in (s/"organize").glob("*/[HY]*.npz")),
         "外折权限")
    for stage in (predict, score):
        try:
            stage.main(s)
        except ValueError as error:
            need("已有" in str(error), "非预期二次调用异常")
        else:
            raise AssertionError("意外放行二次调用")
    print(json.dumps({"synthetic": True, "cpu": cpu, "passed": True, "datasets": len(DATA),
                      "folds": stamp["folds"], "rejected_repeats": 2, "closed": 60}))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        work = Path(sys.argv[1]).resolve()
        demo(work)
        unit = sys.argv[2]
        target = predict if (work/"private/predict01").is_dir() else fit
        target.worker(work, unit)
    elif len(sys.argv) == 2 and sys.argv[1] in ("--cpu", "--gpu"):
        run(sys.argv[1] == "--cpu")
    else:
        raise SystemExit(2)
