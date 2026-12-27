"""05a 冻结与预测的独立复核。只读训练、验证和预测产物，不读 H 输入或标签。"""
from pathlib import Path
import hashlib
import json
import math
import sys

import numpy as np


METHODS = "gin gcn sage gatv2 pna ginmean sets gru transformer full time logit constant".split()


def assert_ok(x):
    if not x:
        raise ValueError("冻结、验证或预测记录不一致")


def fingerprint(path):
    assert_ok(path.is_file() and not path.is_symlink())
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def obj(path):
    return json.loads(path.read_bytes())


def array(path, n):
    v = np.load(path, allow_pickle=False)
    assert_ok(v.shape == (n,) and v.dtype == np.float64 and ((v >= 0.) & (v <= 1.)).all())
    return v


def validation(y, p, balanced, majority):
    """按降序整组计正负，直接算秩对和阈值。"""
    order = np.argsort(-p, kind="stable")
    values = p[order]
    npos, nneg = int(y.sum()), int(len(y)-y.sum())
    end = np.where(np.r_[values[1:] != values[:-1], True])[0]
    tp = np.r_[0, np.cumsum(y[order], dtype=np.int64)[end]]
    fp = np.r_[0, end+1]-tp
    area = int(((tp[1:]+tp[:-1])*np.diff(fp)).sum())/(2*npos*nneg)
    if majority:
        assert_ok(len(end) == 1)
        return area, 0. if npos >= nneg else math.nextafter(1., 2.)
    tn = nneg-fp
    objective = (tp*nneg+tn*npos) if balanced else (tp+tn)
    u = values[end]
    lo, hi = u[1:], u[:-1]
    mids = lo+(hi-lo)*.5
    candidates = np.r_[math.nextafter(1., 2.), np.where(mids > lo, mids, hi), 0.]
    possible = candidates[objective == objective.max()]
    cut = min(possible, key=lambda q: (abs(q-.5), q))
    return area, float(cut)


def inspect(root, step, expected):
    assert_ok(root.is_dir() and not (root/"halt").exists() and not (root/"label-opened.json").exists())
    assert_ok(not (root/"results.json").exists() and step in ("frozen", "sealed"))
    check = root/(step+".json")
    assert_ok(fingerprint(check) == expected)
    reg, chosen, frozen = [obj(root/(s+".json")) for s in ("registered", "chosen", "frozen")]
    assert_ok(frozen["registration"] == chosen["registration"] == fingerprint(root/"registered.json")
              and frozen["choice"] == fingerprint(root/"chosen.json") and
              reg["commit"] == chosen["commit"] == frozen["commit"])
    assert_ok(reg["time_ns"] < chosen["time_ns"] < frozen["time_ns"])
    source = root/"training"/"train-source.json"
    assert_ok(fingerprint(source) == reg["source"])
    meta = obj(source)
    validation_path = source.parent/"V.npz"
    assert_ok(fingerprint(validation_path) == meta["files"]["V.npz"])
    with np.load(validation_path, allow_pickle=False) as x:
        y = x["y"].astype(np.int64)
    assert_ok(np.array_equal(np.unique(y), [0, 1]) and len(y) == meta["splits"]["V"])
    assert_ok(reg["primary"] == meta["primary"] and meta["primary"] in ("balanced", "accuracy"))
    groups, all_trials, worst = {}, {}, 0.
    assert_ok(set(chosen["models"]) == set(METHODS))
    early, fixed, confirm = set(), set(), set()
    for i, method in enumerate(METHODS):
        count = 8 if i < 9 or method == "logit" else 40 if i < 11 else 1
        screen = [0] if i >= 11 else [5101, 5102]
        spec = chosen["models"][method]
        names = [[f"{method}-{option:02}-{s}" for s in screen] for option in range(count)]
        extra = [f"{method}-{spec['index']:02}-{s}" for s in range(5111, 5119)] if i < 11 else []
        candidates = sum(names, [])
        early.update(candidates)
        if extra:
            confirm.update(extra)
        else:
            fixed.update(names[spec["index"]])
        for token in candidates+extra:
            folder = root/"models"/token
            stamp = folder/"record.json"
            doc = obj(stamp)
            weights = folder/(token+(".pt" if i < 9 else ".txt" if i < 11 else ".npy"))
            assert_ok(fingerprint(stamp) == frozen["files"][token] and doc["key"] == token
                      and doc["reload_exact"] and doc["model"] == method and doc["commit"] == reg["commit"]
                      and fingerprint(weights) == doc["weights"] and doc["end_ns"] < frozen["time_ns"])
            if token in candidates:
                assert_ok(doc["stage"] == "screen" and chosen["entries"][token] == frozen["files"][token]
                          and doc["end_ns"] < chosen["time_ns"])
            else:
                assert_ok(doc["stage"] == "confirm" and chosen["time_ns"] < doc["start_ns"])
            vfile = folder/"validation.npy"
            assert_ok(fingerprint(vfile) == doc["val_file"])
            p = array(vfile, len(y))
            exact, t = validation(y, p, reg["primary"] == "balanced", method == "constant")
            assert_ok(t == doc["threshold"] and exact == doc["val_auc"])
            hist = [q["val_auc"] for q in doc["epochs"]]
            worst = max(worst, abs(max(hist)-exact))
            assert_ok(worst <= 1.e-10 and hist.index(max(hist))+1 == doc["chosen"])
            all_trials[token] = doc
        values = [sum(all_trials[k]["val_auc"] for k in keys)/len(keys) for keys in names]
        assert_ok(spec["mean_auc"] == values and spec["index"] == values.index(max(values)))
        groups[method] = dict(selected=spec["index"], config=spec["config"], edges=spec["edges"],
                              screened=count, n_final=len(extra) or 1)
    assert_ok(len(early) == 313 and len(confirm) == 88 and len(fixed) == 2 and
              set(frozen["files"]) == early|confirm == {p.name for p in (root/"models").iterdir()}
              and set(chosen["entries"]) == early and set(frozen["entries"]) == confirm|fixed)
    for token, h in frozen["entries"].items():
        e = all_trials[token]
        assert_ok(h == frozen["files"][token] and e["config"] == groups[e["model"]]["config"])
    for k, entry in all_trials.items():
        if entry["model"] == "gin":
            assert_ok(entry["initial"] == all_trials[k.replace("gin", "ginmean")]["initial"]
                      if entry["stage"] == "screen" else
                      entry["initial"] == next(e["initial"] for e in all_trials.values()
                          if e["model"] == "ginmean" and e["seed"] == entry["seed"]))
    notes = dict(stage=step, commit=reg["commit"], registration=frozen["registration"],
                 outcome_opened=False, receipt=expected, fits=len(all_trials), selected=len(frozen["entries"]),
                 max_auc_error=worst, hyperparameters=groups)
    if step == "frozen":
        assert_ok(not (root/"input.npz").exists() and not (root/"input-opened.json").exists()
                  and not (root/"released.json").exists() and not any((root/"outputs").iterdir()))
        return notes
    seal = obj(check)
    released = obj(root/"released.json")
    assert_ok(seal["release"] == fingerprint(root/"released.json") and
              released["freeze"] == fingerprint(root/"frozen.json") and
              frozen["time_ns"] < obj(root/"input-opened.json")["start"] < released["time_ns"] < seal["time_ns"])
    assert_ok(set(seal["entries"]) == set(frozen["entries"]) == {p.name for p in (root/"outputs").iterdir()})
    for token, h in seal["entries"].items():
        folder = root/"outputs"/token
        assert_ok(fingerprint(folder/"record.json") == h)
        p = obj(folder/"record.json")
        assert_ok(p["fitted"] == frozen["entries"][token] and p["key"] == token
                  and p["weights"] == all_trials[token]["weights"]
                  and p["threshold"] == all_trials[token]["threshold"]
                  and p["probabilities"] == fingerprint(folder/"prob.npy")
                  and p["n"] == released["n"] and p["opened"] == fingerprint(folder/"opened.json")
                  and released["time_ns"] < p["start_ns"] < p["end_ns"] < seal["time_ns"])
        array(folder/"prob.npy", released["n"])
    return dict(**notes, predictions=len(seal["entries"]), n=released["n"], frozen=released["freeze"])


if __name__ == "__main__":
    print(json.dumps(inspect(Path(sys.argv[1]), sys.argv[2], sys.argv[3]), sort_keys=True, indent=2))
