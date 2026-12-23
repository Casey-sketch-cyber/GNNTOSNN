"""03e 的真实历史只读交叉核对、一次性凭证及拒绝重放测试。"""
import json
from itertools import count
import subprocess
from types import SimpleNamespace

import pytest
import torch

from conftest import ROOT, make_model, small_batch
from gnn2snn.convert.receiver_timing import SITES, calibrate
from gnn2snn.receiver_gate import CASES


@pytest.fixture(autouse=True)
def scripts(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    monkeypatch.chdir(ROOT)


def test_sources():
    from receiver_io import PLAN, archive, base_record, metadata, old_floor, read, PREV

    assert old_floor() == {"DC": 5117, "DD": 5124}
    sums = []
    for cell, seed in CASES:
        h, base = base_record(cell, seed)
        sample = dict(base, spec=PLAN, node_sha256=h)
        metadata(sample, sample["commit"], "100", cell, seed)
        if seed == 41:
            i = 0 if cell.startswith("mnist") else 1
            old = dict(read(PREV/f"check-{i}.json"), spec=PLAN, node_sha256=h)
            metadata(old, old["commit"], "check-gin", cell, 41)
        with pytest.raises(ValueError):
            metadata(dict(sample, input_sha256=[]), sample["commit"], "100", cell, seed)
        sums.append(sum(archive(x)["correct"] for x in base["rows"]))
    assert [sum(sums[:4]), sum(sums[4:])] == [8952, 4470]


def test_no_new_table_or_retry(tmp_path):
    from receiver_io import freeze, restore, validate_lock

    b, model = small_batch("mnist-sp"), make_model("mnist-sp", "gin").eval().double()
    th = {k: torch.ones(model.cfg.width, dtype=torch.double) for k in SITES}
    plans, _ = calibrate(model, b, th)
    path = tmp_path/"locked.pt"
    locked = freeze(path, plans, th)
    validate_lock(locked, model.cfg.width)
    assert torch.equal(restore(path, locked, th)["M"]["offset"], plans["M"]["offset"])
    with pytest.raises(FileExistsError):
        freeze(path, plans, th)
    th[SITES[1]][0] = .5
    with pytest.raises(ValueError):
        restore(path, locked, th)
    path.write_bytes(b"broken")
    with pytest.raises(ValueError):
        restore(path, locked, th)


def args(out, phase="check-gin"):
    return SimpleNamespace(out=out, phase=phase, published=None, commit="a"*40)


def test_deadline_and_claim(monkeypatch, tmp_path):
    import receiver_queue as q

    a = args(tmp_path)
    # 合成任务不消耗实际时间，注入非零的单调时钟与墙钟。
    monkeypatch.setattr(q, "time", SimpleNamespace(monotonic=count(step=.1).__next__,
                                                  time_ns=count(step=200_000_000).__next__))
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: SimpleNamespace(returncode=0))
    q.supervise(a, ["synthetic"])
    assert q.receipt(tmp_path, "check-gin")["returncode"] == 0
    with pytest.raises(FileExistsError):
        q.supervise(a, ["synthetic"])
    with pytest.raises(ValueError):
        q.supervise(args(tmp_path, "101"), ["synthetic"])

    def timeout(cmd, timeout, check):
        assert timeout == 10_790 and not check
        raise subprocess.TimeoutExpired(cmd, timeout)

    monkeypatch.setattr(subprocess, "run", timeout)
    with pytest.raises(subprocess.TimeoutExpired):
        q.supervise(args(tmp_path, "100"), ["synthetic"])
    with pytest.raises(FileExistsError):
        q.supervise(args(tmp_path, "100"), ["synthetic"])
    with pytest.raises(ValueError):
        q.budget(tmp_path, "101")
    rec = tmp_path/"queue-100.json"
    r = json.loads(rec.read_bytes())
    assert r["status"] == "indeterminate"
    for seconds in (125, 10791):
        r.update(status="complete", returncode=0, seconds=seconds, end_ns=r["start_ns"]+seconds*10**9)
        rec.write_text(json.dumps(r))
        if seconds == 125:
            assert q.budget(tmp_path, "101") == 10675
        else:
            with pytest.raises(TimeoutError):
                q.budget(tmp_path, "101")


def test_101_needs_public_signature(tmp_path, monkeypatch):
    import audit_receiver as audit
    fake = tmp_path/"published-100.json"
    fake.write_text("[]")
    pub = tmp_path/"remote.json"
    pub.write_text("[1]")
    verdict = {"trigger": True}
    monkeypatch.setattr(audit, "public", lambda *a: ([1, 2], verdict))
    for p in (None, fake, pub):
        with pytest.raises(ValueError):
            audit.release(tmp_path, "commit", p)
    pub.write_bytes(fake.read_bytes())
    assert audit.release(tmp_path, "commit", pub) == [1, 2]
    verdict["trigger"] = False
    with pytest.raises(ValueError):
        audit.release(tmp_path, "commit", pub)


def test_full_summary_and_pair_order(tmp_path):
    from torch_geometric.data import Batch
    from audit_receiver import check_cal, check_layers, pair_sums
    from receiver_io import save_once
    from receiver_timing import private_path
    from gnn2snn.convert.receiver_metrics import evaluate

    ds = "mnist-sp"
    cell = ds+"/gin"
    model = make_model(ds, "gin").eval()
    sample = small_batch(ds, dtype=torch.float).to_data_list()
    th = {k: torch.rand(model.cfg.width)+.2 for k in SITES}
    cal = Batch.from_data_list([sample[i % len(sample)] for i in range(256)])
    plans, info = calibrate(model, cal, th)
    check_cal(info, model.cfg.width)
    batches = []
    for size in (512, 488):
        b = Batch.from_data_list([sample[i % len(sample)] for i in range(size)])
        b.y = torch.arange(size) % 10
        batches.append((None, b))
    rec, paired = evaluate(model, batches, th, plans, plans["A"]["offset"])
    for arm in rec["arms"].values():
        check_layers(arm, rec["shape"])
    rec["c"] = 0
    rec["pairs_sha256"] = save_once(private_path(tmp_path, "100", cell, 41, 0), paired)
    data = [dict(seed=41, cell=cell, rows=[rec])]
    assert pair_sums(tmp_path, "100", data)[cell] == paired.tolist()
    rec["arms"]["A"]["layers"][SITES[3]]["prefix4_sse16"] += 1
    with pytest.raises(ValueError):
        check_layers(rec["arms"]["A"], rec["shape"])


def test_released_evidence():
    from receiver_evidence import ROOT as results, derive, read

    data = derive()
    assert read(results/"evidence.json") == data
    assert data["confirmation"] is None
    m, c = (data["cells"][key] for key in ("mnist-sp/gin", "cifar10-sp/gin"))
    assert [x["replay"]["rows_with_layer_difference"] for x in (m, c)] == [12, 12]
    assert [x["replay"]["same_source"]["same_sign"] for x in (m, c)] == [10, 12]
    assert [x["replay"]["same_source"]["first_events_changed"] for x in (m, c)] == [1, 4]
    assert [x["replay"]["correct"]["offset_changed"] for x in (m, c)] == [0, 0]
    assert [x["lower"] for x in c["node_objective_J_vs_M"].values()] == [12]+[0]*6
    assert [x["higher"] for x in c["node_objective_J_vs_M"].values()] == [0]+[12]*6
