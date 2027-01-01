"""04o 模拟训练、筛选封存、确认登记和确认封存，不接触真实图或任何既有权重。"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest
import torch
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))

import readout_audit as audit
import readout_train as train
import run_readout_train as run
from batch_packed import synthetic
from direct_export import read
from gin_inputs import packed
from gin_learn import job_meta
from gin_study import content_hash
from readout_data import OLD_SHA, SPLIT, sources
from readout_model import PLANS, Run, initial, profiles, screen


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as fp:
        json.dump(record, fp, allow_nan=False)


def simulate(root, extra, same):
    commit = "a"*40
    f, v = sources()
    r, w = [dict(count=n, nodes=m, edges=e, **{k: content_hash([n, k])
            for k in ("file", "input", "indices")}) for n, m, e in (
                (30000, f["nodes"]-1000, f["edges"]-8000), (5000, 1000, 8000))]
    save(root/"data.json", dict(previous=OLD_SHA, seed=SPLIT, source=f["file"],
                                splits=dict(R=r, V=v, W=w)))
    for card in (0, 1):
        records = [dict(keys=[j.key for j in wave], side="s" if wave[0].steps else "a",
                        lanes=4, card=card, train_seconds=2. if extra else 4.1,
                        val_seconds=.8, peak=1024) for wave in profiles(card)]
        save(root/f"profile{card}.json", dict(plans=PLANS, commit=commit, start_ns=1,
                                              end_ns=3, card=card, measured=records))
    save(root/"budget.json", audit.budget(root, commit))
    for phase, start, output, freeze in (("screen", 10, "selected", audit.freeze_screen),
                                         ("confirm", 10000, "frozen", audit.freeze)):
        jobs, reg = audit.make_registration(root, commit, phase, start)
        reg.update(initial=initial(jobs))
        save(root/(phase+".json"), reg)
        assert reg["extra"] == extra
        for i, job in enumerate(jobs):
            card = (job.seed-1) % 2
            t = start+10*(i+1)
            count = 3000 if same else 3000+job.percent+job.l2
            history = [dict(epoch=k, train_loss=1., train_score=61., lr=.004,
                            val_loss=1., val_score=count/50, train_seconds=1., val_seconds=1.)
                       for k in (1, 2)]
            row = dict(**job_meta(job, commit), registration=content_hash(reg),
                       versions=reg["versions"], parameters=1, init=reg["initial"][job.key],
                       inner_split=SPLIT, card=card, windows=[[card, t, t+5]],
                       weights_file=f"models/{job.key}/best.pt", weights_sha256=content_hash(job.key),
                       last_sha256=content_hash("last"+job.key), device="NVIDIA RTX 6000D",
                       peak_bytes=123, epochs=2, history=history, selected_epoch=1, val_score=count/50,
                       elapsed_seconds=43201., shuffle=[content_hash([job.seed, k]) for k in (1, 2)])
            save(root/"training"/(job.key+".json"), row)
            save(root/"reload"/(job.key+".json"), dict(key=job.key, training=content_hash(row),
                 weights=row["weights_sha256"], epoch=1, val=count, train=20600, card=card))
        obj = freeze(root, commit, reconstruct=True)
        save(root/(output+".json"), dict(obj, frozen_ns=start+8000))
    return commit


@pytest.mark.parametrize("extra,same,n", [(False, True, 64), (True, False, 144)])
def test_whole_flow(tmp_path, extra, same, n):
    commit = simulate(tmp_path, extra, same)
    assert audit.verified(tmp_path, commit)["count"] == n
    target = tmp_path/"reload"/(screen()[0].key+".json")
    original = read(target)
    target.write_text(json.dumps(dict(original, val=1)), encoding="utf8")
    with pytest.raises(ValueError, match="重载"):
        audit.verified(tmp_path, commit)
    # 在模拟回执中恢复正确校验和，单独检验波次交错。
    target.write_text(json.dumps(original), encoding="utf8")
    job = screen()[8]
    path = tmp_path/"training"/(job.key+".json")
    row = read(path)
    row["windows"] = [[0, 25, 30]]
    path.write_text(json.dumps(row), encoding="utf8")
    ack = tmp_path/"reload"/(job.key+".json")
    ack.write_text(json.dumps(dict(read(ack), training=content_hash(row))), encoding="utf8")
    with pytest.raises(ValueError, match="波次"):
        audit.verified_screen(tmp_path, commit)


def test_checkpoint_and_optimizer(tmp_path, monkeypatch):
    j = Run("IL", 20, 1, 1101)
    reg = dict(commit="c"*40, data=dict(seed=SPLIT), initial=initial([j]))
    data = packed(synthetic(6, 111))
    monkeypatch.setattr(train, "should_stop", lambda *a: True)
    train.learn(j, tmp_path, reg, torch.device("cpu"), 0, (data, data))
    # 合成 CPU 只替换正式硬件和轮数校验。其余断点核对仍用原函数。
    monkeypatch.setattr(run, "read_row", lambda r, job, c: read(r/"training"/(job.key+".json")))
    run.check_models(tmp_path, reg["commit"], [j])


def test_four_lanes_pause(tmp_path, monkeypatch):
    root = tmp_path/"fit"
    root.mkdir()
    (tmp_path/"data").mkdir(mode=0o700)
    (tmp_path/"data/W.pt").touch(mode=0)
    monkeypatch.setattr(run, "check_device", lambda c: None)
    monkeypatch.setattr(run, "configure", lambda *a: torch.device("cpu"))
    monkeypatch.setattr(run, "development", lambda *a: None)
    gate, middle = Barrier(4, timeout=10.), Barrier(4, timeout=10.)
    completed = []

    def one(job, *a):
        middle.wait()
        if job == screen()[0]:
            (root/"pause0").touch()
            return False
        completed.append(job.key)
        return True

    monkeypatch.setattr(run, "one", one)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run.lane_train, k, 0, root, screen(), {}, gate) for k in range(4)]
        for f in futures:
            f.result()
    assert sorted(completed) == sorted(j.key for j in screen()[2:8:2])
    assert not (root/"frozen.json").exists()
