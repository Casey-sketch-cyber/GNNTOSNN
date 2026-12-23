"""合成完整矩阵走服务器导出与公开记录复核，不读图、不训练、不调用评测。"""
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path

import pytest

from test_direct_formal import example_clocks, plans


def synthetic(clock, case, seed, reference):
    cfg = case.cfg
    lr = cfg.lr * case.setting["factor"]
    history = []
    for i in range(cfg.epochs):
        if cfg.plus:
            if i < cfg.warmup:
                value = lr * max(1e-6, i/cfg.warmup)
            else:
                progress = (i-cfg.warmup)/(cfg.epochs-cfg.warmup)
                value = lr*(1 + math.cos(math.pi*progress))/2
        else:
            value = lr
        history.append(dict(epoch=i+1, lr=value, train_loss=1., val_loss=1., train_score=40.,
                            val_score=50., train_seconds=2., val_seconds=.2))
        if not cfg.plus and i and i % 11 == 0:
            lr /= 2
            if lr < 1e-5:
                break
    key = case.raw(seed)
    item = {k: deepcopy(clock[k]) for k in (
        "commit", "versions", "direct", "config", "config_path", "config_sha256", "gpu", "batch_size",
        "metric", "split_seed", "archive_sha256", "selection")}
    item.update(seed=seed, mode="full", tuning=False, epochs_limit=cfg.epochs, warmup=cfg.warmup,
                epochs=len(history), selected_epoch=1, val_score=50., history=history, test_score=48.51,
                parameters=reference["parameters"], elapsed_seconds=len(history)*3., peak_allocated_bytes=100,
                weights_file=(Path("full") / key / "teacher.pt").as_posix(),
                weights_sha256=hashlib.sha256(key.as_posix().encode()).hexdigest(),
                test_evaluations=1, test_loss=1.)
    return item


def test_complete_batch_and_prevent_partial_export(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import direct_formal as f
    import report_direct as r

    def save(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding="utf8")

    server, public = tmp_path / "original", tmp_path / "public"
    server.mkdir()
    matrix = plans(f, monkeypatch)
    monkeypatch.setattr(r, "REPORT", public)
    monkeypatch.setattr(r, "registry", lambda *a: None)
    monkeypatch.setattr(r, "revision", lambda: "d"*40)
    checked = []
    monkeypatch.setattr(r, "check_files", lambda p, row, cfg: checked.append(row["weights_file"]))
    (server / "commit").write_text("d"*40)
    for case in matrix:
        clock, _, teachers = example_clocks(r, case, f)
        save((server / "timing" / case.key).with_suffix(".json"), clock)
        save(server / "attempts" / case.key / "try-001.json", clock["attempt"])
        for seed in case.seeds:
            key = case.raw(seed)
            rec = synthetic(clock, case, seed, teachers[0])
            save((server / "reports" / key).with_suffix(".json"), rec)
            directory = server / "full" / key
            directory.mkdir(parents=True)
            for name in ("test-claim.json", "teacher.pt", "checkpoint.pt"):
                (directory / name).touch()
    commit, batch = r.load_batch(matrix, server)
    assert len(set(checked)) == 32 and len(batch) == 12 and commit == "d"*40
    usage = dict(candidates=1, epochs=1, occupied_seconds=1, if_equivalent_seconds=2)
    with pytest.raises(ValueError, match="需要 12"):
        r.output(commit, batch[:-1], usage, server=True)
    assert not public.exists()
    f1 = r.output(commit, batch, usage, server=True)
    assert f1 == r.output(commit, batch, usage, server=True)
    assert len(list(public.rglob("*.json"))) == 33
    head, again = r.load_batch(matrix)
    assert head == commit and f1 == r.output(head, again, usage, check=True)
    interrupted = server / "reports/aborted.test-started.tmp"
    interrupted.touch()
    with pytest.raises(ValueError, match="未完成"):
        r.load_batch(matrix, server)
    interrupted.unlink()
    (server / "attempts" / matrix[0].key / "try-001.json").write_text("{}")
    with pytest.raises(ValueError, match="尝试"):
        r.load_batch(matrix, server)
    c = matrix[1]
    path = public / "trained" / c.key / "seed41.json"
    good = r.read(path)
    for wrong in (dict(test_evaluations=2), dict(test_score=20.001),
                  dict(weights_sha256=batch[1][-1][-1]["weights_sha256"]),
                  dict(parameters=good["parameters"]+1), dict(selected_epoch=2)):
        save(path, {**good, **wrong})
        with pytest.raises(ValueError):
            r.load_batch(matrix)
    with pytest.raises(ValueError, match="内容不一致"):
        r.output(commit, batch, usage, server=True)
    path.unlink()
    with pytest.raises(ValueError, match="路径不符"):
        r.load_batch(matrix)


def test_existing_work_without_checkpoint(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import direct_formal as f

    case = plans(f, monkeypatch)[0]
    work = tmp_path / "full" / case.raw(41)
    work.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="无轮末断点"):
        f.train(case, 41, tmp_path, tmp_path, "cpu")
    assert work.exists()


def test_measure_uses_train_only_and_round_logs(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parent.parent / "scripts"))
    import direct_formal as f
    import report_direct as r

    calls = []
    case = plans(f, monkeypatch)[0]
    clock, _, _ = example_clocks(r, case, f)
    monkeypatch.setattr(f, "identity", lambda *args: deepcopy(clock))
    monkeypatch.setattr(f, "revision", lambda: clock["commit"])
    monkeypatch.setattr(f, "load_split", lambda root, ds, split: calls.append(split) or [1])
    monkeypatch.setattr(f, "Direct", lambda *args: type("Model", (), {"to": lambda self, device: self})())
    monkeypatch.setattr(f, "optimization", lambda *a: (object(), None))
    monkeypatch.setattr(f.torch.cuda, "max_memory_allocated", lambda *a: 4096)
    monkeypatch.setattr(f.torch.cuda, "reset_peak_memory_stats", lambda *a: calls.append("reset"))
    monkeypatch.setattr(f.guard, "thread_counts", lambda: dict(f.guard.THREADS))
    monkeypatch.setattr(f.guard, "check_card", lambda **kwargs: dict(card=0, other_processes=1))
    times = iter([17., 1., 2., 3.])

    def epoch(*args):
        calls.append("epoch")
        return {"seconds": next(times)}

    monkeypatch.setattr(f, "epoch_pass", epoch)
    measured = f.measure(case, tmp_path, "cpu", tmp_path)
    assert calls == ["train", "epoch", "reset", "epoch", "epoch", "epoch"]
    assert measured["mean_seconds"] == 2. and measured["peak_allocated_bytes"] == 4096
    assert len(measured["attempt"]["observations"]) == 8
    r.verify_attempts(tmp_path / "attempts" / case.key, measured)
    with pytest.raises(RuntimeError, match="已有计时"):
        f.measure(case, tmp_path, "cpu", tmp_path)
