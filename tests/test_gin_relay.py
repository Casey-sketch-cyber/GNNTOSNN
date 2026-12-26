"""审计工具只用已归档的训练与验证记录及合成数据。"""
import importlib
import time
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("audit_gin_relay")


def test_history(audit):
    t = audit.read(audit.F / "training/gin-reverse-s801-T8.json")
    assert audit.schedule(t) == t["epochs"]*352
    t["shuffle"][3] = t["shuffle"][4]
    with pytest.raises(ValueError, match="shuffle"):
        audit.schedule(t)
    t = audit.read(audit.F / "training/plus-grid-s802-T0.json")
    assert audit.schedule(t) == 200*2813
    t["history"][99]["lr"] *= 1.01
    with pytest.raises(ValueError, match="lr 100"):
        audit.schedule(t)


def test_first_maximum(audit):
    t = audit.read(audit.OLD / "training/gin-a-06-s801-T0.json")
    i = t["selected_epoch"]
    # 保留早先的同分最高轮，不能取后一个。
    t["history"][i]["val_score"] = t["val_score"]
    assert audit.schedule(t)
    t["selected_epoch"] += 1
    with pytest.raises(ValueError, match="best"):
        audit.schedule(t)


def test_observed_replay(audit):
    key = audit.FAILED
    t = audit.read(audit.F/"training"/(key+".json"))
    p = audit.read(audit.F/"probes"/(key+".json"))
    entry = audit.read(audit.F/"seal.json")["files"][key]
    repeat = audit.replay(audit.F, key, p, t, entry)
    assert repeat == dict(first=-1, repeats=[-1]*10, changed_from_first=[0]*10)
    p["val"]["correct"] += 1
    with pytest.raises(ValueError, match="位图"):
        audit.replay(audit.F, key, p, t, entry)


def test_timing(audit):
    result = audit.active([(0, 10), (5, 15), (15, 20), (30, 35)])
    assert result["peak"] == 2 and result["hours"] == 25/3.6e12
    with pytest.raises(ValueError, match="进程数"):
        audit.active([(1, 2)]*9)


def test_binary_branch_and_off_diagonal(audit):
    acts = dict(layers={f"blocks.{i}.act.0.activation": dict(mean=.25, rms=.25) for i in range(5)},
                blocks={str(i): dict(input=2) for i in range(5)})
    p = dict(activities=acts)
    assert audit.branch([(p, None)], True) == [.25]*5
    assert audit.branch([(p, None)], False) == [.125]*5
    x = np.eye(3, dtype=np.uint8)
    result = audit.contrast(np.zeros_like(x), x, x)
    assert result["fixes"] == [1, 1, 1] and result["excess"] == 0
    assert result["cross"] == pytest.approx(200/3)


def test_seals_before_reads(audit, tmp_path, monkeypatch):
    monkeypatch.setattr(audit, "G", tmp_path)
    monkeypatch.setattr(audit, "read", lambda _: pytest.fail("封存前读了原件"))
    with pytest.raises(ValueError, match="封存"):
        audit.compute()


def test_intervals_and_protection(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_gin_intervals as a
    # 退化分布仍须给出精确点值。第 5 项在 04f 有专门的失训约定。
    assert a.t_interval(2.5, [0., 0.], 5, .025) == [2.5, 2.5]
    assert a.verdict(False, 5, 1.94, 25., None, ["rate"], [23., 27.], [23., 27.]) == "contribution"
    assert a.verdict(True, 3, 1., 2., None, ["snorm"], [1., 3.], [1., 3.]) == "unclear"
    assert a.verdict(True, 2, 1.448, 2., 1.4, [], [1., 3.], [1., 3.]) == "unclear"
    with pytest.raises(ValueError, match="不一致"):
        a.same([1., 2.], [1., 2.0001])


def test_logs_require_scheduled_jobs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import audit_gin_server as srv

    rows, hashes = {}, {}
    start = time.time_ns()+60_000_000_000
    for wave, jobs in (("first", range(8)), ("last", range(8, 10))):
        folder = tmp_path/"logs"/("g4g_"+wave)
        folder.mkdir(parents=True)
        (folder/"exit").write_text("0")
        inner = Path(srv.__file__).with_name("launch_gin_transfer.sh").read_bytes().replace(b"\r\n", b"\n")
        (folder/"batch.sh").write_bytes(wave.encode()+b"\n"+inner+b'date -u +"%F %T"\n')
        hashes[folder.name] = srv.digest(folder/"batch.sh")
        (folder/"batch.log").write_text(f"done {wave} failures=0\n")
        for i in jobs:
            key = f"plus-snorm-s{i+801}-T8" if i < 5 else f"plus-anorm-s{i+796}-T0"
            record = (f"start {key} after 0 epochs\nprogress {key} 1 2.5\n"
                      f"complete {key} 1 epochs\nverified {key}\n")
            (folder/f"job-{i}.log").write_text(record)
            (folder/f"job-{i}.status").write_text("0")
            rows[key] = dict(epochs=1, history=[dict(epoch=1, train_seconds=2, val_seconds=.5)],
                             windows=[[1, start, start+1]], card=1)
    monkeypatch.setattr(srv, "WAVES", hashes)
    verified = srv.check_logs(tmp_path, rows, True, {})
    assert verified["epoch_lines"] == 10 and verified["embedded"] == {k: srv.LAUNCH for k in hashes}
    bad = tmp_path/"bad.sh"
    bad.write_bytes((folder/"batch.sh").read_bytes().replace(b"#!/usr/bin/env bash\n", b"#!/usr/bin/env bash\n#\n"))
    with pytest.raises(AssertionError):
        srv.launcher(bad)
    last = folder/"job-9.log"
    last.write_text(last.read_text().replace("1 2.5", "1 2.6"))
    with pytest.raises(AssertionError):
        srv.check_logs(tmp_path, rows, True, {})
    last.write_text(last.read_text().replace("1 2.6", "1 2.5").replace("s805", "s804"))
    with pytest.raises(AssertionError):
        srv.check_logs(tmp_path, rows, True, {})


@pytest.mark.parametrize("threshold,steps", [(2, 8), (4, 8), (2, 16), (4, 16)])
def test_single_if(audit, threshold, steps):
    import torch
    from spikingjelly.activation_based import neuron, surrogate

    points = torch.from_numpy(np.linspace(-threshold/2, 1.5*threshold, 4001)).requires_grad_()
    model = neuron.IFNode(v_threshold=float(threshold), v_reset=None, surrogate_function=surrogate.ATan(),
                          detach_reset=False, step_mode="m").double()
    model(points.expand(steps, -1)).mean(0).sum().backward()
    np.testing.assert_allclose(points.grad.numpy(), audit.scalar_derivative(threshold, steps),
                               rtol=1e-10, atol=1e-10)


def test_selected_state_and_update_chain(tmp_path, monkeypatch, audit):
    from hashlib import sha256

    import audit_gin_server as srv
    import torch

    # 不写权重或断点，仅用两个无内容的路径和内存中的合成状态核对断言。
    folder = tmp_path.resolve()
    for fname in ("best.pt", "last.pt"):
        (folder/fname).touch()
    empty = sha256(b"").hexdigest()
    rng = torch.tensor([1, 2], dtype=torch.uint8)
    row = dict(key="example", batch_size=16, parameters=117850, weights_sha256=empty,
               epochs=200, selected_epoch=1, peak_bytes=10, elapsed_seconds=12, val_score=65,
               history=[dict(epoch=i, val_score=65) for i in range(1, 201)],
               shuffle=[sha256(rng.numpy().tobytes()).hexdigest()], params=dict(decay=1e-5))
    probe = dict(last_sha256=empty, weights_sha256=empty, selected_epoch=1, case=dict(variant="snorm"))

    def model(n):
        return {f"bn{i}.num_batches_tracked": torch.tensor(2813*n) for i in range(26)}

    group = dict(params=[0], lr=0, weight_decay=1e-5, decoupled_weight_decay=True)
    averages = dict(step=2813*200, exp_avg=torch.zeros(117850), exp_avg_sq=torch.zeros(117850))
    state = dict(history=row["history"], done=True, selected_epoch=1, windows=[], shuffle=row["shuffle"],
                 peak=10, elapsed=12, meta=dict(key="example"), best=model(1), model=model(200),
                 rng=dict(shuffle=rng), optimizer=dict(param_groups=[group], state={0: averages}),
                 scheduler=dict(last_epoch=200, _last_lr=[0]))
    row["windows"] = []
    best = model(1)

    def load(path, *, map_location, weights_only):
        assert map_location == "cpu" and weights_only
        return best if path.name == "best.pt" else state

    monkeypatch.setattr(srv.torch, "load", load)
    assert srv.ckpt(folder, row, probe) == 562600
    for target, field, corrupt in ((averages, "step", 562599), (state, "done", False),
                                   (best, "bn7.num_batches_tracked", torch.tensor(0)),
                                   (group, "weight_decay", 0.)):
        with monkeypatch.context() as mp, pytest.raises(AssertionError):
            mp.setitem(target, field, corrupt)
            srv.ckpt(folder, row, probe)


def test_server_time_and_single_owner(audit, tmp_path, monkeypatch):
    import json
    import os

    import audit_gin_server as srv

    def write(path, data, stamp):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf-8")
        os.utime(path, ns=(stamp, stamp))

    start = (int(time.time())-100)*10**9
    base = tmp_path.resolve()
    root = base/"gnntosnn-04g-transfer"
    write(base/"gnntosnn-04f-mechanism-r1/seal.json", {}, start-10**9)
    for dest in (root/"registration.json", base/(root.name+".register.json")):
        write(dest, {}, start)
    files = {}
    for i in range(10):
        name = f"plus-example-{i}"
        (root/"models"/name).mkdir(parents=True)
        probe = dict(key=name, training_key=name, start_ns=start+3*10**9, end_ns=start+4*10**9,
                     weights_sha256=str(i), last_sha256=str(10+i), card=1)
        train = dict(key=name, epochs=200, weights_sha256=str(i), card=1,
                     windows=[[1, start+10**9, start+2*10**9]])
        probe["training_sha256"] = srv.value_hash(train)
        write(root/"training"/(name+".json"), train, start+2*10**9)
        pp = root/"probes"/(name+".json")
        write(pp, probe, start+4*10**9)
        files[name] = dict(training=srv.value_hash(train), probe=srv.digest(pp))
    write(root/"seal.json", dict(registration=srv.value_hash({}), files=files), start+5*10**9)
    monkeypatch.setattr(srv, "ckpt", lambda *args: 562600)
    monkeypatch.setattr(srv, "check_logs", lambda *args: {})
    monkeypatch.setattr(srv.torch, "set_num_threads", lambda n: None)
    result = srv.verify_server(root, base)
    assert result["steps"] == {"new": 5626000} and result["total_epochs"] == 2000
    # 写入比封存晚的体检文件，正文与 SHA 保持不变，仍应被拒绝。
    write(pp, probe, start+6*10**9)
    with pytest.raises(AssertionError):
        srv.verify_server(root, base)
    write(pp, probe, start+4*10**9)
    write(base/(root.name+".register.json"), {"tampered": True}, start)
    with pytest.raises(AssertionError):
        srv.verify_server(root, base)


def test_alignment_and_missing_seed(audit):
    rows = {}
    for family, names in (("gin", "a s common reverse astrong sstrong sd10 ad10 scale clip grid"),
                          ("plus", "s a snodrop anodrop snorm anorm")):
        for name in names.split():
            samples = {}
            for seed in range(801, 807 if family == "gin" else 806):
                v = 62 if name == "s" else 60
                level = 64 if seed == 803 and name == "ad10" else 65
                samples[seed] = (None, dict(history=[dict(train_score=level, val_score=v, val_loss=1.)]*130))
            rows[family, name] = samples
    aligned = audit.at_training_level(rows)
    assert aligned["gin-s-common"]["target65_width5"]["validation_delta"] == 2
    assert aligned["gin-sd10-ad10"]["target65_width5"] == {"not_reached": [803]}
    assert audit.fixed_windows(rows)["s-common"]["e91_100"]["val_score"]["positive"] == 6
    del rows["gin", "s"][801]
    for routine in (audit.fixed_windows, audit.at_training_level):
        with pytest.raises(ValueError):
            routine(rows)


def test_old_architecture_history(audit):
    pilots = audit.other_architectures()
    assert len(pilots) == 4
    data = pilots["cifar10-sp-gcn-T8"]
    assert set(data) == {"41", "95"}
    assert np.mean([r["best"] for r in data.values()], axis=0) == pytest.approx([55.95, 58.94])
    assert all(r["lr"] == [.001, .004] for r in data.values())


def test_activity_counts_and_graph_head(audit):
    x = dict(n=10, silent=7, histogram=[7, 2, 0, 0, 0, 0, 0, 0, 1])
    layers = {f"blocks.{i}.mlp.{j}": x for j in (2, 5) for i in range(4)}
    layers["head.1"] = dict(n=1000, silent=1000)
    p = dict(activities=dict(graphs=512, layers=layers))
    r = audit.occupancy([(p, None)], "gin", True)["average"]
    assert r["nodes_zero"] == r["residual_zero"] == 70
    assert r["residual_step_zero"] == 87.5
    assert r["residual_active_spikes"] == 10/3 and r["nodes_active_once"] == 200/3
    layers["blocks.1.mlp.2"] = dict(x, silent=6)
    with pytest.raises(ValueError, match="发放次数"):
        audit.occupancy([(p, None)], "gin", True)


def test_transfer_choice_must_clear_every_check(audit):
    assert audit.candidate_base({"goal": "both"})["candidate"] is None
    gain = dict(key="gain", welch=dict(adjusted=[.001, 1]), crossed=dict(adjusted=[.2, 1]),
                sensitivity={k: dict(welch=[.01, 1], crossed=[.02, 1]) for k in ("uniform", "envelope")})
    check = dict(key="interaction", flagged=[], sensitivity={k: dict(flagged=[]) for k in ("uniform", "envelope")})
    summary = dict(goal="unclear", tests=[gain, check])
    assert audit.candidate_base(summary)["candidate"] == "04g"
    gain["sensitivity"]["uniform"]["crossed"][0] = 0
    assert audit.candidate_base(summary)["candidate"] == "04e"
    gain["sensitivity"]["uniform"]["crossed"][0] = .001
    check["sensitivity"]["envelope"]["flagged"].append("anorm")
    assert audit.candidate_base(summary)["candidate"] == "04e"


def test_receipt_and_quarantine_checks(audit, monkeypatch, tmp_path):
    import json

    import audit_gin_intervals as a

    old = audit.read(audit.F/"registration.json")
    seal = audit.read(audit.F/"seal.json")
    assert len(audit.provenance(audit.F, old, seal, False)) == 22
    with pytest.raises(ValueError, match="训练版本"):
        audit.provenance(audit.F, dict(old, commit="0"*40), seal, False)
    with pytest.raises(ValueError, match="维度"):
        a.same(1., [1., 1.])
    monkeypatch.setattr(a, "check_case", lambda *args: {})
    report = audit.read(audit.F/"summary.json")
    a.verify(False, {}, report)
    report["tests"][2]["sensitivity"] = {}
    with pytest.raises(ValueError, match="隔离"):
        a.verify(False, {}, report)
    meta = dict(old, commit=audit.TRAIN_G, plan_commit="0ae656f3667e78a4c7cf048acc144bd0ab1f5ff2", handover={})
    monkeypatch.setattr(audit, "RELEASE_G", audit.content({}))
    proof = tmp_path/"release/1.json"
    proof.parent.mkdir()
    proof.write_bytes(json.dumps({}).encode())
    salt = {"release": {"1": audit.fingerprint(proof.read_bytes())}}
    assert audit.provenance(tmp_path, meta, salt, True) == {}
    proof.write_bytes(b"{ }")
    with pytest.raises(ValueError, match="交接封存"):
        audit.provenance(tmp_path, meta, salt, True)


def test_synthetic_migration_intervals(audit):
    from gin_transfer_stats import calculate, overall

    # 只用合成对错，各走原汇总和独立审计。沿用正式五万次抽样，包含首测偏差及相应包络。
    generator = np.random.default_rng(902698)
    rows, scores, probes, train, wide = {}, {}, {}, {}, {}
    for name, n, tr in (("a", 2500, 26000), ("s", 2300, 27000), ("snorm", 2510, 25200), ("anorm", 2480, 29000)):
        y = np.arange(n-12, n+13, 6)
        first, low, high = [], [], []
        for index, correct in enumerate(y):
            mask = generator.permutation(5000) < correct
            z = mask.copy()
            if index == 1 and name == "anorm":
                z[np.flatnonzero(mask)[0]] = False
            pairs = np.stack([z, mask]).astype(np.int16)
            first.append(pairs[0])
            low.append(pairs.min(0))
            high.append(pairs.max(0))
            rows["plus", name, 801+index] = int(correct), tr, pairs
        scores[name], probes[name], train[name] = y, np.stack(first), [tr]*5
        wide[name] = np.stack(low), np.stack(high)
    tests = calculate(probes, train, scores, wide)
    data = dict(tests=tests, goal=overall(tests))
    checks = audit.verify(True, rows, data)
    assert len(checks) == 4 and checks[0]["delta"] == 4.2
    tests[0]["sensitivity"]["uniform"]["welch"][0] += .1
    with pytest.raises(ValueError, match="不一致"):
        audit.verify(True, rows, data)
