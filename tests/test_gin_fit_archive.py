"""04k 在临时目录串联两套合成归档。绝不读取正式留出数据。"""
import sys

import numpy as np
import pytest
from conftest import ROOT
from test_gin_dose_report import fixture, write

sys.path.insert(0, str(ROOT/"scripts"))
import gin_fit as f
import gin_fit_audit as audit
import gin_fit_stats as stats
from direct_export import read
from gin_fit_budget import plans
from gin_learn import job_meta
from gin_mech_probe import packed_bits
from gin_noise_sources import lf
from gin_study import content_hash

SECOND = 10**9


def paired(root, monkeypatch):
    first, second = root/"before", root/"after"
    initial = f.check_initial()
    previous = fixture(first, True, commit=f.PREVIOUS, initial=initial, patch=monkeypatch)
    # 预检中读取 911–918 的任一文件均拦下，04j 的清单、划分和筛选可以核对。
    from pathlib import Path
    original = Path.open

    def deny(path, *args, **kwargs):
        if path.is_relative_to(previous) and ("-s91" in path.name or path.parent.name in
                                              ("reload", "opened", "holdout")):
            pytest.fail("提前读入确认结果")
        return original(path, *args, **kwargs)
    with monkeypatch.context() as m:
        m.setattr(Path, "open", deny)
        old = audit.bind(previous)
    assert old["recovery_commit"] == f.RECOVERY
    for filename in ("seal", "frozen", "incident"):
        target = previous/(filename+".json")
        payload = target.read_bytes()
        changed = read(target)
        changed["recovery_commit"] = "0"*40
        import json
        target.write_text(json.dumps(changed), encoding="utf8")
        with pytest.raises(ValueError):
            audit.bind(previous)
        target.write_bytes(payload)
    folder = second/"records"
    commit = "9"*40
    write(second/"approval.json", dict(commit=commit, plan_commit=f.LOCK))
    write(folder/"origin.json", dict(prior=old, start_ns=old["done_ns"]+SECOND, commit=commit,
                                     plan=f.PLAN_SHA, lock=f.LOCK))
    for card in (0, 1):
        data = [dict(side=side, lanes=len(batch), keys=[j.key for j in batch],
                     train_seconds=1., val_seconds=.3, peak=2**29) for side, batch in plans(card)]
        write(folder/f"profile{card}.json", dict(card=card, commit=commit, measured=data))
    budget = audit.budget(folder, commit)
    write(folder/"budget.json", budget)
    start = old["done_ns"]+30*SECOND
    reg = dict(commit=commit, plan=f.PLAN_SHA, plan_commit=f.LOCK, budget=content_hash(budget),
               data=old["data"], initial=initial, start_ns=start, versions=old["versions"])
    write(folder/"registration.json", reg)
    records = {}
    for j in f.jobs():
        history = [dict(epoch=1, train_score=60., val_score=56., train_loss=1., val_loss=1.,
                        train_seconds=42000., val_seconds=1200., lr=j.config().lr)]
        card = (j.seed-1) % 2
        row = dict(**job_meta(j, commit), weights_file=f"models/{j.key}/best.pt", peak_bytes=1,
                   epochs=1, history=history, selected_epoch=1, elapsed_seconds=43200.,
                   val_score=56., card=card, parameters=1, device="NVIDIA RTX 6000D",
                   init=initial[str(j.seed)][j.recipe.tag], last_sha256="c"*64,
                   weights_sha256=content_hash(j.key), registration=content_hash(reg),
                   inner_split=41027, versions=reg["versions"],
                   windows=[[card, start, start+43200*SECOND]], shuffle=["d"*64])
        records[j.key] = row
        write(folder/"training"/(j.key+".json"), row)
        write(folder/"reload"/(j.key+".json"), dict(key=j.key, training=content_hash(row),
              weights=row["weights_sha256"], epoch=1, val=2800, train=36000, card=card))
    frozen = dict(**audit.freeze(folder, commit), frozen_ns=start+43201*SECOND)
    write(folder/"frozen.json", frozen)
    when = frozen["frozen_ns"]
    for j in f.jobs():
        row = records[j.key]
        entry = dict(key=j.key, frozen=content_hash(frozen), training=content_hash(row),
                     weights=row["weights_sha256"], epoch=1, card=row["card"], start_ns=when+1)
        write(folder/"opened"/(j.key+".json"), entry)
        n = 2600 + (100 if j.recipe.tag == "gt20" else 0)
        write(folder/"holdout"/(j.key+".json"), dict(**entry, done_ns=when+2, correct=n,
              bitmap=packed_bits(np.arange(5000) < n)))
        when += 3
    write(folder/"seal.json", audit.finish(folder, commit))
    write(second/"receipt.json", dict(commit=commit, exit=0, seal=lf(folder/"seal.json"),
          frozen=lf(folder/"frozen.json"), previous_seal=old["seal"]))
    return first, second


def test_joint_review(tmp_path, monkeypatch):
    first, second = paired(tmp_path, monkeypatch)

    def run():
        return stats.compute(second, first, second/"approval.json", first/"approval.json", draws=48)

    summary = run()
    assert summary["count"] == 48
    assert summary["gates"]["gt20"]["all_four"] and not summary["gates"]["st20"]["all_four"]
    assert len(summary["groups"]) == 12 and len(summary["tests"]) == 18
    assert summary["tests"][12]["labels"] == ["gt20", "st20"]
    assert summary["tests"][12]["delta"] == 2.
    monkeypatch.setattr(stats, "calculate", lambda *a: pytest.fail("未核准便开始统计"))
    for r in first, second:
        p = next((r/"records/holdout").glob("*.json"))
        data = p.read_bytes()
        p.write_bytes(data+b" ")
        with pytest.raises(ValueError, match="封存目录"):
            run()
        p.write_bytes(data)
    fpath = second/"records"/"registration.json"
    data = read(fpath)["data"]
    for key in ["indices", "input", "count", "source", "nodes", "edges"]:
        other = read(fpath)["data"]
        other["splits"]["H"][key] = "modified"
        with pytest.raises(ValueError):
            audit.compare_data(data, other)


def test_order_and_identity(tmp_path, monkeypatch):
    first, second = paired(tmp_path, monkeypatch)
    folder = second/"records"
    job = f.jobs()[0]
    p = folder/"training"/(job.key+".json")
    a = read(p)
    a["init"] = "1"*64
    p.unlink()
    write(p, a)
    with pytest.raises(ValueError, match="训练来源"):
        audit.verify_frozen(folder, a["commit"])
