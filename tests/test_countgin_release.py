"""外折推理和唯一计分的保护条件。只用合成数据。"""
import copy
import sys
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from countgin import isolation, learn, predict, score
from countgin.base import DATA, FOLDS, fingerprint, record, save_pack
from countgin.schedule import assignment
from countgin.spec import ALL, CLASSIC, CONFIRM, NETS
from countgin.synthetic import synthetic
from test_countgin_pipeline import fake_freeze


def zeros(key, n):
    return {method: np.zeros((3 if method in NETS else 1, n), np.int32) for method in ALL}


def fake_plans(complete):
    return predict.plans_for(complete, {k: v for k, v in assignment("predict").items()
                                       if k.startswith("rb-0-")})


def test_selected_reproduce_validations(tmp_path, fake_freeze, monkeypatch):
    _, complete, train = fake_freeze
    plans = fake_plans(complete)
    h = synthetic("rb", 10, 8, 5421)
    h.pop("y")
    packs = {"T": {name: train[name] for name in ("ptr", "colors")}, "H": h}
    lib = tmp_path/"kernel05b.so"
    source = complete["models"]["rb-0"]
    cc = predict.once(tmp_path, lib, "rb", "cpu", packs, plans["rb-0-cpu"])
    assert set(cc) == set(CLASSIC)
    for m in CLASSIC:
        assert fingerprint(cc[m][0].astype(np.int32)) == source[m]["selected"][0]["reload"]
    captured = []
    forward = learn.forward

    def note(model, bank):
        assert not model.training and bank.targets is None
        out = forward(model, bank)
        captured.append(fingerprint(out.cpu().numpy()))
        return out

    monkeypatch.setattr(learn, "forward", note)
    nn = predict.once(tmp_path, lib, "rb", "net", {"H": h}, plans["rb-0-net"],
                      device="cuda" if torch.cuda.is_available() else "cpu")
    assert set(nn) == set(NETS)
    assert captured == [t["reload"] for m in NETS for t in source[m]["selected"]]
    assert len(captured) == 45
    with pytest.raises(ValueError, match="不得读"):
        predict.once(tmp_path, lib, "rb", "net", {"H": dict(h, y=np.zeros(10))},
                     plans["rb-0-net"], device="cpu")
    bad = copy.deepcopy(complete)
    bad["models"]["rb-0"]["gind"]["selected"][0]["seed"] = 5210
    with pytest.raises(ValueError, match="入选模型"):
        fake_plans(bad)
    bad = copy.deepcopy(plans["rb-0-cpu"])
    bad["wl"][0]["hash"] = "a"*64
    with pytest.raises(ValueError, match="来源不符"):
        predict.once(tmp_path, lib, "rb", "cpu", packs, bad)


@pytest.mark.parametrize("kind", ["dtype", "length", "seed", "class", "missing", "excess", "device"])
def test_output_requirements(kind):
    x = {m: zeros("r5", 10)[m] for m in NETS}
    assert predict.validate(x, "net", "r5", 10) == 45
    if kind == "dtype":
        x["gin"] = x["gin"].astype(float)
    elif kind == "length":
        x["gind"] = x["gind"][:, :9]
    elif kind == "seed":
        x["gind"] = x["gind"][0]
    elif kind == "class":
        x["switch"][0, 1] = 5
    elif kind == "missing":
        x.pop("broadcast")
    elif kind == "excess":
        x["wl"] = x["gin"]
    with pytest.raises(ValueError):
        predict.validate(x, "other" if kind == "device" else "net", "r5", 10)


def target_fixture(s, monkeypatch, collide=False):
    (s/"organize").mkdir()
    (s/"private").mkdir()
    files, predictions, datasets = {}, {}, {}
    locked = {}
    for key, (_, _, k, _, _) in DATA.items():
        folder = s/"organize"/key
        folder.mkdir()
        for fold in FOLDS:
            g = np.arange(k, dtype=np.int32)+(0 if collide else k*fold)
            p = folder/f"Y{fold}.npz"
            files[f"{key}/{p.name}"] = save_pack(p, {"y": np.arange(k, dtype=np.int32), "g": g},
                                                 True)
            locked[f"{key}/{p.name}"] = isolation.metadata(p)
            predictions[key, fold] = zeros(key, k)
        datasets[key] = {"split": {"fold_classes": [[1]*k]*10, "fold_groups": [k]*10,
                                   "groups": 10*k}}

    def source(s, key, i, stage):
        assert stage == "score"
        name = f"{key}/Y{i}.npz"
        return {name: files[name]}

    monkeypatch.setattr(score, "sources", source)
    return {"datasets": datasets}, predictions, locked


def test_all_targets_open_once_and_no_repeat(tmp_path, monkeypatch):
    args = target_fixture(tmp_path, monkeypatch)
    directory = tmp_path/"private/score01"
    opened, expected = score.monitor(tmp_path)
    with pytest.raises(ValueError, match="越界"):
        (tmp_path/"organize/rb/Y3.npz").read_bytes()
    assert not opened
    result = score.pair_once(tmp_path, *args, directory)
    assert len(list(directory.glob("*-*.json"))) == 30
    assert set(result) == set(DATA)
    assert len(opened) == len(set(opened)) == 30 and opened == expected
    assert all(isolation.metadata(p)[3] == 0 for p in (tmp_path/"organize").glob("*/*.npz"))
    with pytest.raises(FileExistsError):
        score.pair_once(tmp_path, *args, directory)
    with pytest.raises(ValueError, match="重复"):
        (tmp_path/"organize/rb/Y0.npz").read_bytes()


def test_group_overlap_blocks(tmp_path, monkeypatch):
    args = target_fixture(tmp_path, monkeypatch, collide=True)
    with pytest.raises(ValueError, match="签名跨折"):
        score.pair_once(tmp_path, *args, tmp_path/"private/score01")
    assert all(isolation.metadata(p)[3] == 0 for p in (tmp_path/"organize").glob("*/*.npz"))
    assert (tmp_path/"private/score01/started.json").is_file()
    assert (tmp_path/"private/score01/rb-0.json").exists()
    assert not (tmp_path/"private/score01/paired.json").exists()


@pytest.mark.parametrize("event", ["interrupted", "hash", "extra", "ctime", "symlink", "alias"])
def test_failure_closes_targets(tmp_path, monkeypatch, event):
    path = tmp_path/"Y.npz"
    content = {"y": np.array([0]), "g": np.array([0])}
    if event == "extra":
        content["x"] = np.array([0])
    sha = save_pack(path, content, sealed=True)
    state = isolation.metadata(path)
    arg = path
    if event == "interrupted":
        def fail(_):
            raise OSError("synthetic failure")

        monkeypatch.setattr(Path, "read_bytes", fail)
    elif event == "hash":
        sha = "f"*64
    elif event == "ctime":
        state[1] -= 1
    elif event == "symlink":
        arg = tmp_path/"link"
        arg.symlink_to(path)
    elif event == "alias":
        (tmp_path/"alias").hardlink_to(path)
    with pytest.raises(OSError if event == "interrupted" else ValueError):
        score.reveal_single(arg, sha, state)
    assert path.stat().st_mode & 0o777 == 0


def test_prediction_failure_closes_all_inputs(tmp_path, monkeypatch):
    for f in ("organize", "private", "private/fit01", "reports"):
        (tmp_path/f).mkdir()
    record(tmp_path/"private/fit01/start.json", {"environment": {}, "kernel": "demo"})
    path = tmp_path/"organize/H0.npz"
    save_pack(path, {"none": np.array([])}, sealed=True)
    dummy = {"rb-0-net": {}}
    monkeypatch.setattr(predict, "authorize", lambda: ("demo", {"freeze": "f"}))
    monkeypatch.setattr(predict, "assignment", lambda *_: dummy)
    monkeypatch.setattr(predict, "versions", lambda *a, **kw: {})
    monkeypatch.setattr(predict, "get_manifest", lambda *_: {"packages": {}})
    monkeypatch.setattr(predict, "seal_state", lambda *_: {})
    monkeypatch.setattr(predict, "sealed_fit", lambda *_: {})
    monkeypatch.setattr(predict, "plans_for", lambda *_: dummy)
    monkeypatch.setattr(predict, "check_gpu", lambda: [])
    monkeypatch.setattr(predict, "transition", lambda *_: [path])

    def stop(*_):
        assert isolation.metadata(path)[3] == 0o400
        raise RuntimeError("test")

    monkeypatch.setattr(predict, "schedule", stop)
    with pytest.raises(RuntimeError, match="test"):
        predict.main(tmp_path)
    assert isolation.metadata(path)[3] == 0
    assert not (tmp_path/"private/predict01/sealed.json").exists()
    assert not (tmp_path/"reports/predicted.json").exists()
    with pytest.raises(ValueError, match="已有"):
        predict.main(tmp_path)


def test_cross_commit_constraints(tmp_path, monkeypatch):
    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=Synthetic", "-c", "user.email=test@localhost",
             "-c", "commit.gpgsign=false", *args], cwd=tmp_path, text=True).strip()

    def change(name):
        path = mod/name
        path.write_text("fixture", encoding="utf8")
        git("add", ".")
        git("commit", "-m", "synthetic")
        return git("rev-parse", "HEAD")

    git("init", "-q")
    mod = tmp_path/"scripts/countgin"
    mod.mkdir(parents=True)
    monkeypatch.setattr(predict, "ROOT", tmp_path)
    monkeypatch.setattr(score, "ROOT", tmp_path)
    fit = change("fit.py")
    test = change("predict.py")
    current = change("score.py")
    model = change("network.py")
    doc = {"manifest": isolation.MANIFEST, "closed": isolation.CLOSED, "fit": fit}
    monkeypatch.setattr(predict, "guarded", lambda *_: (test, doc))
    assert predict.authorize() == (test, doc)
    score.check_version(test, current)
    monkeypatch.setattr(predict, "guarded", lambda *_: (model, doc))
    with pytest.raises(subprocess.CalledProcessError):
        predict.authorize()
    with pytest.raises(subprocess.CalledProcessError):
        score.check_version(test, model)


@pytest.mark.parametrize("visible", [None, "0", "1", "0,1"])
def test_score_requires_hidden_gpu(tmp_path, monkeypatch, visible):
    if visible is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    doc = {"manifest": score.MANIFEST, "closed": score.CLOSED}
    monkeypatch.setattr(score, "guarded", lambda *_: ("dummy", doc))
    with pytest.raises(ValueError, match="设备"):
        score.main(tmp_path)
    assert not list(tmp_path.iterdir())
