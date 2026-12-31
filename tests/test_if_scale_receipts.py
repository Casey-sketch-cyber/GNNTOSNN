"""04n 合成全流程。只生成模拟记录，任何检查都不访问原数据、真实权重或真实实验目录。"""
import json
import sys

import numpy as np
import pytest
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))

import if_scale_audit as audit
from direct_export import read
from gin_learn import job_meta
from gin_mech_probe import packed_bits
from gin_study import content_hash
from if_scale_data import SPLIT
from if_scale_model import PLAN_SHA, initial, jobs, waves


def write(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as out:
        json.dump(obj, out, allow_nan=False)


def make_simulation(root, with_g):
    commit = "c"*40
    for card in range(2):
        records = []
        for group in waves(card, True):
            j = group[0]
            records.append(dict(keys=[x.key for x in group], side=j.kind, card=card, lanes=4,
                                train_seconds=9. if j.arm == "G" and not with_g else 4.,
                                val_seconds=1., peak=(65 if j.arm == "G" and not with_g else 8)*2**30))
        write(root/f"profile{card}.json", dict(start_ns=1, end_ns=3, card=card, plan=PLAN_SHA,
                                              measured=records, commit=commit))
    write(root/"budget.json", audit.budget(root, commit))
    reg = audit.make_registration(root, commit, 10)
    assert reg["with_g"] is with_g
    reg["initial"] = initial(with_g)
    write(root/"registration.json", reg)
    history = [dict(epoch=i, lr=.004, train_loss=1., train_score=60., val_loss=1., val_score=60.,
                    train_seconds=1., val_seconds=1.) for i in (1, 2)]
    group = jobs(with_g)
    for i, j in enumerate(group):
        card = (j.seed-1) % 2
        times = 100+10*i
        row = dict(**job_meta(j, commit), registration=content_hash(reg), versions=reg["versions"],
                   card=card, windows=[[card, times, times+5]], inner_split=SPLIT,
                   parameters=1, weights_file="models/"+j.key+"/best.pt",
                   weights_sha256=content_hash(j.key), last_sha256=content_hash("last"+j.key),
                   device="NVIDIA RTX 6000D", peak_bytes=123, init=reg["initial"][j.key],
                   epochs=len(history), history=history, selected_epoch=1, val_score=60.,
                   elapsed_seconds=43201., shuffle=[content_hash([j.seed, epoch]) for epoch in (1, 2)])
        write(root/"training"/(j.key+".json"), row)
        write(root/"reload"/(j.key+".json"), dict(key=j.key, training=content_hash(row),
              weights=row["weights_sha256"], epoch=1, val=3000, train=21000, card=card))
    frozen = dict(audit.freeze(root, commit, reconstruct=True), frozen_ns=2000)
    write(root/"frozen.json", frozen)
    fp = content_hash(frozen)
    write(root/"release.json", dict(frozen=fp, commit=commit, start_ns=3000))
    rng = np.random.default_rng(12044)
    for i, j in enumerate(group):
        rec = read(root/"reload"/(j.key+".json"))
        start = {k: rec[k] for k in ("key", "epoch", "weights", "card", "training")}
        start.update(start_ns=3100+10*i, frozen=fp)
        hits = rng.random(5000) < .6
        write(root/"opened"/(j.key+".json"), start)
        write(root/"holdout"/(j.key+".json"), dict(start, done_ns=3105+10*i, bitmap=packed_bits(hits),
                                                  correct=int(hits.sum())))
    write(root/"seal.json", audit.finish(root, commit))
    return commit


@pytest.mark.parametrize("with_g", [True, False])
def test_complete_and_refuse_changed_receipts(tmp_path, with_g):
    commit = make_simulation(tmp_path, with_g)
    seal = read(tmp_path/"seal.json")
    assert seal == audit.finish(tmp_path, commit)
    assert len(seal["files"]) == 6+4*(120 if with_g else 112)
    first = jobs(with_g)[0]
    target = tmp_path/"holdout"/(first.key+".json")
    original = read(target)
    target.write_text(json.dumps(dict(original, correct=original["correct"]+1)), encoding="utf8")
    with pytest.raises(ValueError, match="位图"):
        audit.finish(tmp_path, commit)
    target.write_text(json.dumps(original), encoding="utf8")
    target = tmp_path/"reload"/(first.key+".json")
    original = read(target)
    target.write_text(json.dumps(dict(original, val=original["val"]-1)), encoding="utf8")
    with pytest.raises(ValueError, match="重载"):
        audit.verified(tmp_path, commit)
