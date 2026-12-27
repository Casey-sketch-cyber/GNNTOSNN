"""在全合成小样本上走完整 313+88 清单。没有数据归档路径或真实 GPU 要求。"""
import time

import numpy as np
import pytest

import forum_execute as controller
import forum_fit as fit
import forum_runs as runs
from forum_archive import read, save, sha, LOCK
from forum_features import FULL_WIDTH, TIME_WIDTH, NODE_NAMES, scaler, tensors
from forum_metrics import score_all
from forum_prepare import pack
from forum_specs import GRID, digest


def fake(n, seed):
    rng = np.random.default_rng(seed)
    parent = rng.integers(0, np.maximum(1, np.arange(17)), size=(n, 17), dtype=np.int16)
    dt = rng.integers(1, 50, size=(n, 17))
    pub = rng.integers(1500000000, 1510000000, n)
    node = tensors(pub, pub[:, None]+np.cumsum(dt, axis=1), parent)
    node["y"] = (np.arange(n)%3 == 0).astype(np.uint8)
    return node


def setup_sources(folder):
    base = folder/"prefix-synthetic"
    base.mkdir()
    a, b, hidden = fake(156, 909), fake(57, 9), fake(145, 18)
    files = {}
    for key, value in [("T", a), ("V", b), ("stats", scaler(a))]:
        files[key+".npz"] = pack(base/(key+".npz"), **value)
    splits = dict(T=len(a["y"]), V=len(b["y"]), H=len(hidden["y"]))
    train_source = dict(commit=controller.DATA_COMMIT, plan=LOCK, splits={k: splits[k] for k in ("T", "V")},
                        files=files, schema=dict(nodes=list(NODE_NAMES), time_width=TIME_WIDTH,
                                                 full_width=FULL_WIDTH), primary="accuracy")
    save(base/"train-source.json", train_source)
    files["H-local.npz"] = pack(base/"H-local.npz", y=hidden.pop("y"),
                                weeks=(np.arange(splits["H"])//7).astype(np.int16))
    files["H-input.npz"] = pack(base/"H-input.npz", **hidden)
    closed = {}
    for name in ("H-local.npz", "H-input.npz"):
        (base/name).chmod(0)
        closed[name] = (base/name).stat().st_ctime_ns
    manifest = dict(commit=controller.DATA_COMMIT, plan=LOCK,
                    splits={s: dict(eligible=n, n=n) for s, n in splits.items()},
                    missing_and_clock={s: {"conflicts": 0} for s in splits},
                    exclusions={k: {} for k in splits}, primary="accuracy", files=files, coverage_sha256="toy")
    save(base/"manifest.json", manifest)
    verified = dict(commit=controller.DATA_COMMIT, n=256, mismatches=0, max_float32_difference=0.,
                    rechecked=dict(n_missing=79, n_affected=18, conflicts={s: 0 for s in splits}),
                    manifest=sha(base/"manifest.json"))
    save(base/"verified.json", verified)
    proof = dict(commit="synthetic", data_commit=controller.DATA_COMMIT, coverage="toy", protocol=LOCK,
                 approved=["Codex", "Claude", "Gemini"], prefix=base.name, versions=runs.versions(),
                 closed_ns=closed, grid=digest(GRID), source=sha(base/"train-source.json"),
                 manifest=sha(base/"manifest.json"), verified=sha(base/"verified.json"))
    save(folder/"synthetic.json", proof)
    return base, proof


def test_ensure_closed_on_failure(tmp_path):
    base, proof = setup_sources(tmp_path)
    controller.source_gate(base, proof)
    name = base/"H-local.npz"
    with pytest.raises(ValueError, match="留出来源"):
        controller.closed_read(name, "bad", lambda p: None)
    assert name.stat().st_mode & 0o777 == 0
    changed = dict(proof, closed_ns={**proof["closed_ns"], name.name: 0})
    with pytest.raises(ValueError, match="变更时间"):
        controller.source_gate(base, changed)
    with pytest.raises(ValueError, match="留出未处于"):
        (base/"H-input.npz").chmod(0o400)
        controller.source_gate(base, proof)


def test_panel_seal_and_score(tmp_path, monkeypatch):
    pytest.importorskip("lightgbm")
    base, proof = setup_sources(tmp_path)
    tmp_path.chmod(0o700)
    root = tmp_path/"fit-test"
    approval = tmp_path/"synthetic.json"
    cards = {"0": "a", "1": "b"}
    def device(lane):
        if not lane.startswith("net"):
            return "cpu", {}
        return "cpu", dict(card=int(lane[3]), uuid_hash=cards[lane[3]])
    monkeypatch.setattr(runs, "lane_device", device)
    for mod in (runs, fit):
        monkeypatch.setattr(mod, "EPOCHS", 1)
        monkeypatch.setattr(mod, "BOOST", 1)
    monkeypatch.setattr(controller, "score_all", lambda *args: score_all(*args, draws=85))
    commit = proof["commit"]
    controller.stage(root, commit, approval, sha(approval), cards, base)
    with pytest.raises(ValueError, match="已占用"):
        controller.stage(root, commit, approval, sha(approval), cards, base)
    with pytest.raises(ValueError, match="进程或记录缺失"):
        runs.select(root, commit)
    def phase(step):
        lanes = runs.phase_lanes(step)
        entry = root/(step+"-start.json")
        save(entry, dict(stage=step, time_ns=time.time_ns(), lanes=lanes,
                         registration=sha(root/"registered.json"), dependency=controller.manifest_dependency(root, step)))
        for lane in lanes:
            controller.permit_worker(root, commit, step, lane)
        save(root/(step+"-done.json"), dict(start=sha(entry), time_ns=time.time_ns(), lanes=lanes,
                                            registration=sha(root/"registered.json")))
        controller.completed(root, step)
    phase("screen")
    runs.select(root, commit)
    assert len(read(root/"chosen.json")["entries"]) == 313
    phase("confirm")
    runs.freeze(root, commit)
    frozen = read(root/"frozen.json")
    assert len(frozen["files"]) == 401 and len(frozen["entries"]) == 90
    assert not (root/"input.npz").exists()
    with pytest.raises(ValueError):
        controller.release_input(root, commit, base, proof, "0")
    controller.release_input(root, commit, base, proof, sha(root/"frozen.json"))
    assert (base/"H-local.npz").stat().st_ctime_ns == proof["closed_ns"]["H-local.npz"]
    assert (base/"H-input.npz").stat().st_mode & 0o777 == 0
    with pytest.raises(ValueError):
        controller.release_input(root, commit, base, proof, sha(root/"frozen.json"))
    phase("infer")
    runs.seal_predictions(root, commit)
    assert len(read(root/"sealed.json")["entries"]) == 90
    with pytest.raises(ValueError):
        controller.score(root, commit, base, proof, "bad")
    earlier = (base/"H-input.npz").stat().st_ctime_ns
    assert earlier == read(root/"released.json")["reclosed_ns"]
    with monkeypatch.context() as m:
        def invalid_read(path):
            data = read(path)
            if path.name == "released.json":
                data["reclosed_ns"] = earlier+1
            return data
        m.setattr(controller, "read", invalid_read)
        with pytest.raises(ValueError, match="再次封存的时间"):
            controller.score(root, commit, base, proof, sha(root/"sealed.json"))
    assert not (root/"label-opened.json").exists()
    assert (base/"H-local.npz").stat().st_ctime_ns == proof["closed_ns"]["H-local.npz"]
    controller.score(root, commit, base, proof, sha(root/"sealed.json"))
    assert (base/"H-local.npz").stat().st_mode & 0o777 == 0
    with pytest.raises(ValueError):
        controller.score(root, commit, base, proof, sha(root/"sealed.json"))
    result = read(root/"results.json")
    assert result["weekly"] == sha(root/"weekly.json") and result["n"] == 145
    assert len(result["main"]["contrasts"]) == 12 and result["sensitivity"]["descriptive_only"]
    corrupt = next((root/"outputs").glob("*/prob.npy"))
    with corrupt.open("ab") as fp:
        fp.write(b"fail")
    with pytest.raises(ValueError):
        runs.audit_predictions(root, read(root/"registered.json"))
    (root/"halt").touch()
    with pytest.raises(ValueError, match="停核"):
        runs.get_reg(root, commit)


def test_stage_lock_and_threshold_edge_cases(tmp_path):
    from forum_metrics import threshold, END, bounds, scaled_delta, aggregate
    y = np.array([0, 1], dtype=np.uint8)
    x = np.array([.5, np.nextafter(.5, 1.)])
    t = threshold(y, x, "accuracy")
    assert t == x[1] and np.array_equal(x >= t, y)
    assert threshold(y, np.full(2, .2), "accuracy", True) == 0.
    assert END > 1 > x[1]
    y = np.array([1]*100+[0]*100, dtype=np.uint8)
    p, other = y.astype(float), y.astype(float)
    other[4] = .01
    row = aggregate(y, p, .5, np.arange(200)%3)
    alt = aggregate(y, other, .5, np.arange(200)%3)
    for key in ("accuracy", "balanced"):
        assert scaled_delta([row]*8, [alt]*8, key) == .5
    assert bounds(.5, np.full(20, .5), 10)["passed"]
    assert not bounds(.5, np.zeros(20), 10)["passed"]
    assert not bounds(.49, np.full(20, .49), 10)["passed"]
    assert not bounds(-.5, np.full(20, -.5), 10)["passed"]
    base, proof = setup_sources(tmp_path)
    source = read(base/"manifest.json")
    wrong = {"T": {"invalid_parent": 20}, "V": {}, "H": {}}
    source["exclusions"] = wrong
    save(tmp_path/"new.json", source)
    (tmp_path/"new.json").replace(base/"manifest.json")
    proof["manifest"] = sha(base/"manifest.json")
    checked = read(base/"verified.json")
    checked["manifest"] = proof["manifest"]
    save(tmp_path/"new.json", checked)
    (tmp_path/"new.json").replace(base/"verified.json")
    proof["verified"] = sha(base/"verified.json")
    with pytest.raises(ValueError, match="结构异常"):
        controller.source_gate(base, proof)


def test_hardware_exclusivity(monkeypatch):
    def query(cmd, text=True):
        if "query-compute-apps" in cmd[1]:
            return ""
        return "0, NVIDIA RTX 6000D, GPU-aa, 85000, 0, 0\n1, NVIDIA RTX 6000D, GPU-bb, 85000, 0, 1"
    monkeypatch.setattr(controller.subprocess, "check_output", query)
    assert controller.card_hashes(controller.cards_available()) == {"0": digest("aa"), "1": digest("bb")}
    monkeypatch.setattr(controller.subprocess, "check_output", lambda *args, **kwargs: "12345")
    with pytest.raises(ValueError, match="物理卡在使用"):
        controller.cards_available()
