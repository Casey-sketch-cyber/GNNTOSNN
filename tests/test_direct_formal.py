"""任务 04 正式矩阵、独占计时、一次性保护与成本口径。"""

import json
from pathlib import Path
from statistics import stdev

import pytest


@pytest.fixture
def formal(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import direct_formal
    import report_direct

    return direct_formal, report_direct


def plans(module, monkeypatch):
    monkeypatch.setattr(module, "frozen", lambda: None)
    monkeypatch.setattr(module, "read", lambda _: dict(kind="LIF", threshold=2., factor=.5, steps=4))
    return module.cases()


def test_formal_matrix(formal, monkeypatch):
    f, audit = formal
    from direct_reference import D15, ORIGINAL_COMMIT
    cases = plans(f, monkeypatch)
    matrix = {c.key.as_posix(): c.seeds for c in cases}
    expected = {}
    for ds in ("cifar10-sp", "mnist-sp"):
        for model in ("gcn", "gin"):
            expected[f"{ds}/{model}/T4"] = (41, 95, 12, 35)
            expected[f"{ds}/{model}/T8"] = (41, 95)
        expected[f"{ds}/monet/T4"] = (41, 95)
    for model in ("gcn_plus", "gin_plus"):
        expected[f"cifar10-sp/{model}/T4"] = (0, 1)
    assert matrix == expected and len(cases) == 12
    for case in cases:
        assert case.setting == dict(kind="LIF", threshold=2., factor=.5,
                                    steps=int(case.key.name[1:]))
        clock, records = audit.teacher(case)
        assert len(records) == 4
        assert clock["teacher"]["mean_seconds"] > 0
        assert all(r["commit"] == (D15 if case.cfg.model == "gin_plus" else ORIGINAL_COMMIT)
                   for r in records)
        with pytest.raises(ValueError, match="种子"):
            case.raw(-1)


@pytest.mark.parametrize("marker", ["claim", "marker", "file", "pending"])
def test_block_before_any_data(formal, tmp_path, monkeypatch, marker):
    f, _ = formal
    case = plans(f, monkeypatch)[1]
    key = case.raw(41)
    report = (tmp_path / "reports" / key).with_suffix(".json")
    path = {"claim": tmp_path / "full" / key / "test-claim.json",
            "marker": report.with_suffix(".test-started.tmp"), "file": report,
            "pending": report.with_suffix(".json.tmp")}[marker]
    path.parent.mkdir(parents=True)
    path.touch()
    monkeypatch.setattr(f, "fit", lambda *a, **kw: pytest.fail("不应调用训练或读取数据"))
    with pytest.raises(FileExistsError):
        f.train(case, 41, tmp_path, tmp_path, "cpu")


def test_reject_changed_source(formal, tmp_path, monkeypatch):
    f, _ = formal
    src = tmp_path / "tuning-time.json"
    src.write_text(json.dumps({"windows": []}), encoding="utf8")
    monkeypatch.setattr(f, "REPORT", tmp_path)
    with pytest.raises(ValueError, match="冻结"):
        f.frozen()
    monkeypatch.setattr(f, "FROZEN", f.sha256(src))
    monkeypatch.setattr(f, "report", lambda _: {})
    with pytest.raises(ValueError, match="账目"):
        f.frozen()


def test_four_epochs_and_sample_cost(formal):
    _, report = formal
    from direct_reference import check_clock
    clock = dict(seconds=[99., 2., 3., 4.], mean_seconds=3., peak_allocated_bytes=100)
    check_clock(clock)
    for bad in [dict(mean_seconds=27.), dict(seconds=[2., 3., 4.]),
                dict(seconds=[float("nan"), 2., 3., 4.]), dict(peak_allocated_bytes=0)]:
        with pytest.raises(ValueError, match="计时"):
            check_clock({**clock, **bad})
    rows = [dict(test_score=91., epochs=120, selected_epoch=4),
            dict(test_score=87., epochs=180, selected_epoch=32)]
    a, sd, hours = report.metrics(rows, 12.)
    assert (a, sd, hours) == (89., stdev([91., 87.]), .5)


def test_one_visible_card(formal, monkeypatch):
    f = formal[0].guard
    monkeypatch.setattr(f.subprocess, "check_output", lambda *a, **kw: "0, GPU-abc\n1, GPU-def\n")
    monkeypatch.setattr(f, "gpu_pids", lambda _: set())
    for key in ("0", "1", "GPU-abc", "GPU-def"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", key)
        f.check_card()
    for key in ("", "GPU-xxx", "0,1", "2"):
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", key)
        with pytest.raises(RuntimeError):
            f.check_card()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-def")
    monkeypatch.setattr(f, "gpu_pids", lambda _: set(range(10000000, 10000008)))
    with pytest.raises(RuntimeError, match="进程已满"):
        f.check_card()


def test_expected_file_set(formal, tmp_path):
    _, r = formal
    target = tmp_path / "wanted.json"
    with pytest.raises(ValueError):
        r.check_set(tmp_path, "*.json", [target])
    target.touch()
    r.check_set(tmp_path, "*.json", [target])
    (tmp_path / "extra.json").touch()
    with pytest.raises(ValueError):
        r.check_set(tmp_path, "*.json", [target])


def example_clocks(r, case, f):
    from copy import deepcopy

    baseline, refs = r.teacher(case)
    clock = deepcopy(baseline)
    clock["config"]["lr"] *= case.setting["factor"]
    clock.update(commit="d"*40, direct=case.setting, seconds=[30., 2., 3., 4.],
                 mean_seconds=3., peak_allocated_bytes=2**20, threads=f.guard.THREADS,
                 selection="best_validation", rejected=[], frozen_sha256=f.FROZEN,
                 attempt=dict(status="complete", index=1, seconds=[30., 2., 3., 4.],
                              observations=[dict(card=0, other_processes=0)]*8))
    return clock, baseline["teacher"], refs


def test_report_connects_real_teacher_clock_and_different_seeds(formal, monkeypatch):
    """只借用公开教师计时和记录，用合成行检查汇总。"""
    f, r = formal
    cases = plans(f, monkeypatch)
    batches = []
    for case in cases:
        clock, source, refs = example_clocks(r, case, f)
        synthetic = [dict(seed=s, epochs=120, selected_epoch=80, test_score=41., val_score=42.,
                          elapsed_seconds=999, history=[{"train_seconds": 2.8}]*120)
                     for s in case.seeds]
        batches.append((case, clock, synthetic, source, refs))
    usage = dict(candidates=1, epochs=1, occupied_seconds=60, if_equivalent_seconds=90)
    text = r.summary("synthetic", batches, usage)
    assert "去重后 32 份教师" in text
    assert text.count(" / 120 / 80") == 32
    assert text.count("54.825 ± 3.058") == 2
    assert text.count("中位数较快") == 32
    assert text.count("超过 1.25") == 12
    assert "cifar10-sp/gin_plus/T4" in text.split("## 调参与检查")[-1]
    for _, _, synthetic, _, references in batches:
        for rec in synthetic:
            rec["test_score"] = 99.
    assert "没有触发" in r.summary("synthetic", batches, usage)
    batches[0][2][0].update(test_score=42., elapsed_seconds=12*3600)
    text = r.summary("synthetic", batches, usage)
    assert "达到 12 小时" in text and text.split("## 调参与检查")[-1].count(" / ") == 5


def test_teacher_mean_and_exact_boundary(formal):
    _, r = formal

    def rows(*values):
        return [dict(test_score=v) for v in values]

    teachers = rows(56.50, 50.38, 57.12, 55.30)
    assert r.flagged(rows(51.60, 45.50), teachers)
    assert r.flagged(rows(53., 45.50, 53.50, 53.), teachers)
    assert not r.flagged(rows(52., 52., 52., 52.), teachers)
    for n in (2, 4):
        for i in range(500, 10001):
            assert r.flagged(rows(*([(i-500)/100]*n)), rows(*([i/100]*4)))
            assert not r.flagged(rows(*([(i-499)/100]*n)), rows(*([i/100]*4)))
    with pytest.raises(ValueError):
        r.correct(45.001)
    with pytest.raises(ValueError):
        r.flagged(rows(50., 50.), teachers[:2])


def test_formal_resume_and_single_evaluation(formal, tmp_path, monkeypatch):
    """用合成小图跑真实续训和凭据逻辑。生产版 GPU 身份与轮数由单独的测试核验。"""
    import torch
    from test_training import toy_data
    from gnn2snn.teachers import train as engine

    f, _ = formal
    case = next(c for c in plans(f, monkeypatch) if c.key.as_posix() == "mnist-sp/gcn/T8")
    seed = 41
    graph = toy_data()[:8]
    calls = []

    def load(root, ds, split):
        calls.append(split)
        return graph

    def verify(row, path, cfg, seed, setting, *, tuning, commit):
        assert tuning is False and row["tuning"] is False
        assert row["selection"] == "best_validation" and row["commit"] == commit
        assert row["seed"] == seed and row["config"]["lr"] == cfg.lr*setting["factor"]
        assert row["direct"] == setting == case.setting and row["epochs"] == 2
        assert row["selected_epoch"] == max(row["history"], key=lambda e: e["val_score"])["epoch"]

    monkeypatch.setattr(engine, "load_split", load)
    monkeypatch.setattr(f.guard, "check_storage", lambda *args: None)
    monkeypatch.setattr(f.guard, "registry", lambda *args: None)
    monkeypatch.setattr(engine, "should_stop", lambda cfg, epoch, lr, elapsed: epoch == 2)
    monkeypatch.setattr(f, "check_report", verify)
    monkeypatch.setattr(f, "read", lambda path: json.loads(path.read_bytes()))
    device = torch.device("cpu")
    assert f.fit(case.path, tmp_path, tmp_path, seed, device, full=True, results=tmp_path / "reports",
                 direct=case.setting, stop_after=1) is None
    assert "test" not in calls
    f.train(case, seed, tmp_path, tmp_path, device)
    assert calls.count("test") == 1
    with pytest.raises(FileExistsError):
        f.train(case, seed, tmp_path, tmp_path, device)
    rec = f.read((tmp_path / "reports" / case.raw(seed)).with_suffix(".json"))
    claim = tmp_path / "full" / case.raw(seed) / "test-claim.json"
    assert f.read(claim)["weights_sha256"] == rec["weights_sha256"]
    claim.write_text("{}", encoding="utf8")
    with pytest.raises(ValueError, match="凭据"):
        f.check_files(tmp_path, rec, case.cfg)
    assert calls.count("test") == 1


def test_preflight_requires_all_matching_clocks(formal, monkeypatch, tmp_path):
    f, r = formal
    cases = plans(f, monkeypatch)
    files = []
    monkeypatch.setattr(f, "read", lambda p: json.loads(p.read_bytes()))
    for case in cases:
        clock, _, _ = example_clocks(r, case, f)
        file = (tmp_path / "timing" / case.key).with_suffix(".json")
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(clock), encoding="utf8")
        files.append(file)
    head = "d" * 40
    f.verify_clocks(cases, tmp_path, head)
    last = files[-1]
    good = f.read(last)
    for wrong in ({"commit": "e"*40}, {"mean_seconds": 4.5}, {"test_score": 50.},
                  {"direct": dict(cases[-1].setting, steps=2)}, {"frozen_sha256": "0"*64},
                  {"versions": {k: "9.9.9" for k in good["versions"]}},
                  {"threads": {**f.guard.THREADS, "torch": 2}}):
        last.write_text(json.dumps({**good, **wrong}), encoding="utf8")
        with pytest.raises(ValueError):
            f.verify_clocks(cases, tmp_path, head)
    last.unlink()
    with pytest.raises(ValueError, match="缺失"):
        f.verify_clocks(cases, tmp_path, head)
