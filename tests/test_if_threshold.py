"""03b 的训练图范围、四步阈值选择和双重对照。"""

import json

import pytest
import torch
from conftest import ROOT, make_model, small_batch

from gnn2snn.attribution_gate import SEEDS, SETS
from gnn2snn.convert.attribution import GROUPS, prepare
from gnn2snn.convert.if_threshold import choose, fit_thresholds, grid
from gnn2snn.stage1 import groups


@pytest.fixture(autouse=True)
def script_path(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))


def test_time_order_grid_and_ties():
    # 先正后负已经发放，不能用四步平均输入决定发放次数。
    from if_threshold_reference import search

    level = grid(torch.ones(2, dtype=torch.double))
    assert torch.equal(level[:-4], 2*level[4:])
    x = torch.tensor([[1., 0.], [.25, 0.]], dtype=torch.double)
    early = [x, -x, x, -x]
    late = list(reversed(early))
    a = torch.tensor([[.25, 0.], [1., 0.]], dtype=torch.double)
    g = torch.tensor([0, 3])
    theta, k = choose(early, a, g)
    assert k[0, 0] == 0 and theta[0, 0] == 1.
    assert torch.equal(k[:, 1], torch.zeros(4, dtype=torch.long))
    assert (theta[:, 1] == 1e-3).all()
    for currents in (early, late):
        val, idx = choose(currents, a, g)
        ref, choices = search(currents, a, g)
        assert torch.equal(val, ref) and torch.equal(idx, choices)
        empty = choose(currents, a, None)[0]
        assert torch.equal(val[1], empty) and torch.equal(val[2], empty)
    # 第一组的后发电流无法回补已经抵消的峰值。
    assert not torch.equal(choose(early, x, g)[0], choose(late, x, g)[0])
    with pytest.raises(ValueError):
        choose(early[:3], a, g)
    with pytest.raises(ValueError):
        choose([x, x, x, x * float("nan")], a, g)


@pytest.mark.parametrize("kind", ["gin", "mlp"])
@torch.no_grad()
def test_calibration_isolation_equal_degree_and_readout(kind):
    model = make_model("mnist-sp", kind).eval().double()
    b = small_batch("mnist-sp")
    b.edge_index = torch.empty((2, 0), dtype=torch.long)
    ids = torch.arange(b.num_graphs)
    orig = model(b)
    old = prepare(model, b, ids, 0, {"A": GROUPS})
    new, levels, errors = fit_thresholds(model, b, ids, 0, old)
    assert not new.bounds.numel() and torch.equal(model(b), orig)
    assert len(new.tables["channel"]) == (8 if kind == "gin" else 6)
    for g in GROUPS:
        for key, v in new.tables[g].items():
            assert torch.equal(v, new.tables["channel"][key])
            assert torch.equal(levels[g][key], levels["channel"][key])
        assert errors["new"][g] == errors["new"]["channel"]
    b.y = torch.ones(len(ids), dtype=torch.long)
    with pytest.raises(ValueError, match="无标签"):
        fit_thresholds(model, b, ids, 0, old)


@torch.no_grad()
def test_double_independent_sites_and_pooling():
    from if_threshold_reference import independent_table
    from attribution_reference import gin_explicit

    b = small_batch("mnist-sp")
    ids = torch.arange(b.num_graphs)
    for kind in ("gin", "mlp"):
        model = make_model("mnist-sp", kind).eval().double()
        old = prepare(model, b, ids, 0, {"A": GROUPS})
        new, choices, _ = fit_thresholds(model, b, ids, 0, old)
        labels = groups(b, old.bounds, 0, "train", ids)
        assert old.bounds.numel() == 3
        for g in GROUPS:
            if kind == "mlp":
                for name, theta in new.tables[g].items():
                    assert theta.ndim == (1 if g == "channel" or name.startswith("head.") else 2)
            else:
                w = model.state_dict()
                _, acts = gin_explicit(w, b)
                theta, k = independent_table(w, b, acts, labels[g])
                for site in acts:
                    assert torch.equal(k[site], choices[g][site])
                    assert torch.equal(theta[site], new.tables[g][site])


def synthetic():
    def values(g, gin):
        d = {"channel": 1., "degree": .7 if gin else .96, "random": .97}
        row = dict(error=d[g], accuracy=80., drop=1., agreement=.9, centered_error=.3)
        if gin:
            row["layers"] = {f"blocks.{j}.mlp.{i}": dict(error=.4, bias=-.02)
                             for j in range(4) for i in (2, 5)}
        return row

    def trial(c, gin):
        data = {m: {g: values(g, gin) for g in GROUPS} for m in ("old", "new")}
        cal = {m: {g: 1. for g in GROUPS} for m in ("old", "new")}
        return dict(c=c, **data, cal_error=cal)

    return [dict(cell=k, seed=seed, rows=[trial(c, group != "mlp") for c in range(3)])
            for group, cells in SETS.items() for k in cells for seed in SEEDS]


def test_strict_baseline_and_average_order():
    from gnn2snn.if_threshold_gate import assess
    from report_if_threshold import summary

    rows = synthetic()
    first = assess(rows)
    assert all(first["verdicts"].values())
    assert first["families"]["original"]["cal.R.degree"] == 0
    assert first["mechanism"]
    rows[0]["rows"][0]["new"]["channel"]["error"] = 13.
    assert assess(rows)["cells"]["mnist-sp/gin"]["scores"]["new.channel.error"] == 2.
    assert not assess(rows)["verdicts"]["R"]  # 随机组相对弱化后的逐通道也超过了 10%
    rows = synthetic()
    for item in rows:
        if item["cell"] == "cifar10-sp/gin":
            for r in item["rows"]:
                r["old"]["channel"]["error"] = .5
    result = assess(rows)
    assert result["verdicts"]["R"]
    assert not result["verdicts"]["primary"] and not result["verdicts"]["strong"]
    assert result["families"]["original"]["R*.degree"] == pytest.approx(-.05)
    a = dict(commit="test", difference=0., debug=result, confirmation=None,
             choices=dict.fromkeys(GROUPS, dict(count=1, first=0., last=0., floor=0.)))
    assert "未运行" in summary(a)
    assert "尚未运行" in summary(dict(a, debug=first))
    assert "未运行" not in summary(dict(a, debug=first, confirmation=result))


def test_random_and_missing_data_guards():
    from gnn2snn.if_threshold_gate import assess, verdict

    a = {"R.degree": .2, "R*.degree": .2, "R.random": .09, "R*.random": .09}
    fam = dict(original=a, specified=a.copy(), mlp=a.copy())
    assert verdict(fam)["primary"] and not verdict(fam)["P2"]
    a["R.random"] = .1
    assert not verdict(fam)["primary"]
    for err in (0., float("inf"), float("nan")):
        rows = synthetic()
        for r in rows[0]["rows"]:
            r["new"]["channel"]["error"] = err
        with pytest.raises(ValueError):
            assess(rows)
    with pytest.raises(ValueError):
        assess(synthetic()[1:])
    rows = synthetic()
    rows[0]["rows"].pop()
    with pytest.raises(ValueError):
        assess(rows)


def test_fixed_subsets_history_and_guard(tmp_path):
    from argparse import Namespace
    from attribution_io import CASES, output, read
    from if_threshold import run
    from if_threshold_io import LOCK, OLD, history, partition, release

    for ds, expected in read(LOCK).items():
        cal, ids = partition(ds, expected["train"], "100")
        _, second = partition(ds, expected["train"], "101")
        assert len(ids) == len(second) == 1000
        assert not torch.isin(second, torch.cat([*cal, ids])).any()
    for split in ("test", "val", "debug", "validation"):
        with pytest.raises(ValueError, match="训练图"):
            partition("mnist-sp", 55000, split)
        with pytest.raises(ValueError, match="训练图"):
            run(Namespace(phase=split))
    for cell, seed in CASES:
        record = read(output(OLD, "debug", cell, seed))
        assert len(history(record)[1]) == 3
        record["weights_sha256"] = "changed"
        with pytest.raises(ValueError):
            history(record)
    with pytest.raises(FileNotFoundError):
        release(tmp_path, "nosuchcommit")


@torch.no_grad()
def test_locks_and_corruption(tmp_path):
    from if_threshold_io import MODES, freeze, pack, restore, validate_lock

    b = small_batch("mnist-sp")
    ids = torch.arange(b.num_graphs)
    model = make_model("mnist-sp", "gin").eval().double()
    old = prepare(model, b, ids, 0, MODES)
    new, ks, _ = fit_thresholds(model, b, ids, 0, old)
    path = tmp_path / "table.pt"
    state = pack(old, new, ks)
    locked = freeze(path, state)
    with pytest.raises(FileExistsError):
        freeze(path, state)
    item = dict(c=0, q=old.q, bounds=old.bounds.tolist(), locked=locked)
    validate_lock(json.loads(json.dumps(locked)))
    _, loaded = restore(path, item, "cpu")
    for g in GROUPS:
        assert torch.equal(loaded.offsets["A", g], new.offsets["A", g])
    locked["new"]["random"]["k_sha256"] = "changed"
    with pytest.raises(ValueError):
        restore(path, item, "cpu")
    path.write_bytes(b"invalid")
    with pytest.raises(ValueError):
        restore(path, item, "cpu")


def test_no_101_without_full_positive_readout(tmp_path, monkeypatch):
    import if_threshold_io as io

    monkeypatch.setattr(io, "prerequisite", lambda *args: 0.)
    monkeypatch.setattr(io, "collect", lambda *args: ([], {"verdicts": {"primary": False}}))
    with pytest.raises(ValueError, match="不运行"):
        io.release(tmp_path, "test")


def test_old_records_pass_through_both_branches(tmp_path):
    from attribution_io import CASES, output, read, finish
    from if_threshold_io import LOCK, OLD, PLAN, collect, history
    from gnn2snn.teachers.state import sha256

    mark = "0" * 64
    locked = {"file_sha256": mark}
    for name in ("new", "old"):
        locked[name] = {g: dict(theta_sha256=mark, offset_sha256=mark, k_sha256=mark,
                                histogram=[1] + [0]*32, count=1, first=1., last=0.,
                                floor=0, floor_rate=0.) for g in GROUPS}
    for pair in CASES:
        row = read(output(OLD, "debug", *pair))
        sha, previous = history(row)
        rows = []
        for x in previous:
            a = x["methods"]["A"]
            error = {g: 1. for g in GROUPS}
            rows.append(dict(c=x["c"], bounds=x["bounds"], q=x["q"], locked=locked,
                             new=a, old=a, cal_graph_sha256=mark, cal_error=dict(old=error, new=error)))
        row.update(previous_sha256=sha, rows=rows, spec=PLAN, commit="test", phase="100",
                   input_sha256=[mark, mark])
        p = output(tmp_path, "100", *pair)
        p.parent.mkdir(parents=True, exist_ok=True)
        finish(p, row)
        row.update(phase="101", indices_sha256=read(LOCK)[row["config"]["dataset"]]["101"],
                   prior_sha256=sha256(p))
        q = output(tmp_path, "101", *pair)
        q.parent.mkdir(parents=True, exist_ok=True)
        finish(q, row)
    assert collect(tmp_path, "test", "100")[1] == collect(tmp_path, "test", "101")[1]
    row["rows"][1]["cal_graph_sha256"] = "bad"
    q.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        collect(tmp_path, "test", "101")
