"""05a 早停复核，含计算路径、首次最高、到顶及超出应停时点的反例。"""
import os
import signal

import numpy as np
import pytest

import forum_execute as ctl
import forum_fit as fit
import forum_runs as ledger
from forum_archive import sha
from forum_specs import Trial
from forum_features import scaler
from forum_hardware_check import synthetic


@pytest.mark.parametrize("model,wait", [("gin", 6), ("full", 40)])
def test_multiple_equal_best_and_early_stop(tmp_path, model, wait):
    if model == "full":
        pytest.importorskip("lightgbm")
    tr, val = synthetic(1333, 29), synthetic(500, 30)
    # 验证输入完全相同，但两类都存在，使每一轮 AUROC 恰为 0.5。
    for key in ("node", "full", "parent"):
        val[key][:] = val[key][0]
    val["y"] = np.arange(len(val["y"]), dtype=np.uint8)%2
    t = Trial(model, 0, 5101)
    record = fit.one_fit(t, tr, val, scaler(tr), "balanced", tmp_path/t.key, "cpu")
    if model == "full":
        assert record["params"] == ledger.expected_tree(t)
    values = [row["val_auc"] for row in record["epochs"]]
    assert values == [.5]*(wait+1) and record["chosen"] == 1
    ledger.stopping(values, record["chosen"], 450 if model == "full" else 40, wait)


@pytest.mark.parametrize("limit,wait", [(40, 6), (450, 40)])
def test_inclusive_limit_and_reject_late_stops(limit, wait):
    rising = np.linspace(.5, .9, limit).tolist()
    ledger.stopping(rising, limit, limit, wait)
    at_wait = rising[:-wait]+[.1]*wait
    ledger.stopping(at_wait, limit-wait, limit, wait)
    at_tie = [.5]*(wait+1)
    ledger.stopping(at_tie, 1, limit, wait)
    for bad, chosen in [(at_tie, 2), (at_tie[:-1], 1), (at_tie+[.8], wait+2),
                        (rising+[.95], limit+1), (rising[:-1], limit-1), ([.5, np.nan], 1),
                        ([.2, 1.4], 2), ([], 1)]:
        with pytest.raises(ValueError):
            ledger.stopping(bad, chosen, limit, wait)


def test_fixed_scores_are_not_training_decisions_from_auditor(tmp_path, monkeypatch):
    scores = [.2, .5, .5, .4, .5, .4, .4, .3]
    stream = iter(scores)
    monkeypatch.setattr(fit, "auc", lambda y, p: next(stream))
    t = Trial("gin", 6, 5102)
    a, b = synthetic(67, 9), synthetic(39, 10)
    _, record = fit.train_net(t, a, b, scaler(a), tmp_path/t.filename, "cpu")
    assert [x["val_auc"] for x in record["epochs"]] == scores and record["chosen"] == 2
    ledger.stopping(scores, record["chosen"], 40, 6)


@pytest.mark.parametrize("step", ["screen", "select", "confirm", "freeze"])
def test_authorize_rejects_residue(tmp_path, step):
    (tmp_path/"events").mkdir()
    (tmp_path/"outputs").mkdir()
    extra = ("chosen.json", "confirm-start.json", "confirm-done.json", "events/confirm-tree0")
    if step in ("confirm", "freeze"):
        with pytest.raises(ValueError, match="缺少选择"):
            ledger.authorize_fit(tmp_path, step)
        (tmp_path/"chosen.json").touch()
        extra = ()
    ledger.authorize_fit(tmp_path, step)
    for name in ("input-opened.json", "input.npz", "released.json", "infer-start.json", "infer-done.json",
                 "sealed.json", "label-opened.json", "weekly.json", "results.json", "outputs/bad", "frozen.json",
                 "events/infer-tree0", "halt", *extra):
        path = tmp_path/name
        path.touch()
        with pytest.raises(ValueError):
            ledger.authorize_fit(tmp_path, step)
        path.unlink()
    ledger.authorize_fit(tmp_path, step)


def test_worker_parent_changed(monkeypatch):
    monkeypatch.setenv("FORUM_OWNER", str(os.getpid()))
    with pytest.raises(ValueError, match="主控进程变化"):
        ledger.check_owner()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_reseal_on_control_signal(tmp_path, sig):
    source = tmp_path/"synthetic.npz"
    source.write_bytes(b"synthetic")
    fingerprint = sha(source)
    old = signal.getsignal(sig)
    source.chmod(0)

    def interrupted(path):
        assert path.stat().st_mode & 0o777 == 0o400
        assert callable(signal.getsignal(sig)) and signal.getsignal(sig) != old
        os.kill(os.getpid(), sig)

    with pytest.raises(InterruptedError):
        ctl.interruptible(ctl.closed_read, source, fingerprint, interrupted)
    assert signal.getsignal(sig) == old
    assert source.stat().st_mode & 0o777 == 0
