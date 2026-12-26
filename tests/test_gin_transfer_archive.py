"""用 04e 的公开训练日志作为结构样例，构造独立临时目录验证迁移封存层。"""
import copy
import json
from pathlib import Path

import numpy as np
import pytest


def test_archive_binds_training_probe_and_release(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from gin_mech_probe import packed_bits
    from gin_mech_run import identity
    from gin_study import validation_count
    from gin_transfer import LOCK, jobs, reference
    import gin_transfer_run as run
    from gin_learn import job_meta

    def save(name, value):
        path = tmp_path / (name+".json")
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text(json.dumps(value), encoding="utf8")

    fixture = jobs()
    meta = run.metadata(LOCK, {k: f"{c.seed:064x}" for k, c in fixture.items()})
    save("registration", meta)
    save("release/1", run.released(1, LOCK))
    for i, (key, c) in enumerate(fixture.items(), 1):
        # 复用原训练历史的格式，不调用网络、不加载图片或权重。
        row = copy.deepcopy(reference(c))
        row.update(job_meta(c, LOCK))
        row.update(parameters=117850, init=meta["matrix"][key]["init"], weights_sha256=f"{i:064x}",
                   weights_file=f"models/{key}/best.pt", card=1)
        for w in row["windows"]:
            w[0] = 1
        save("training/"+key, row)
        hits = validation_count(row["val_score"])
        val = dict(n=5000, correct=hits, confidence=.5, ce=1., logit_rms=1.,
                   bits=packed_bits(np.arange(5000)<hits))
        train = dict(n=45000, correct=32000, confidence=.5, ce=1., logit_rms=1.)
        acts = dict(n=1, silent=0, saturated=None, histogram=None, mean=.4, rms=.4)
        metrics = dict(graphs=512, layers={str(j): acts for j in range(21)},
                       blocks={str(j): {"output": 1.} for j in range(5)})
        probe = dict(**identity(LOCK, c, row), start_ns=10, end_ns=20, train=train, val=val,
                     activities=metrics, last_sha256="f"*64, card=1)
        save("probes/"+key, probe)
    sealed, items = run.inventory(tmp_path, meta)
    assert len(items) == len(sealed["files"]) == 10
    assert set(sealed["release"]) == {"1"}
    with pytest.raises(ValueError, match="只允许使用 1 卡"):
        run.released(0, LOCK)
    save("release/1", dict(run.released(1, LOCK), card=0))
    with pytest.raises(ValueError, match="交接文件"):
        run.inventory(tmp_path, meta)
    save("release/1", run.released(1, LOCK))
    probe["weights_sha256"] = "c"*64
    save("probes/"+key, probe)
    with pytest.raises(ValueError, match="体检错配"):
        run.inventory(tmp_path, meta)
    probe["weights_sha256"] = row["weights_sha256"]
    save("probes/"+key, probe)
    row["init"] = "c"*64
    save("training/"+key, row)
    with pytest.raises(ValueError, match="迁移参数"):
        run.inventory(tmp_path, meta)
