"""只用临时张量和已公开的旧日志格式，核对完整项再入队时不训练、不体检、不复测。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch


@pytest.mark.parametrize("delta", [0, -1, 1])
def test_complete_row_is_read_only_across_cards(monkeypatch, tmp_path, delta):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import gin_learn
    import gin_mech_run as run
    from gin_mech_probe import packed_bits
    from gin_mechanism import Case
    from gin_study import validation_count

    def save(path, obj):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(obj), encoding="utf8")

    def bits(n):
        return dict(correct=n, bits=packed_bits(np.arange(5000) < n))

    def snapshot():
        return {p: (run.sha256(p), p.stat().st_mtime_ns) for p in root.rglob("*") if p.is_file()}

    def forbidden(*args, **kwargs):
        pytest.fail("已完成项不应调用训练、首次体检、验证复测或写入")

    commit = "5b1bd46bd3f497c6e7081a92571782687949e506"
    case = Case("plus", "grid", 805)
    root = tmp_path / "mock"
    folder, path = run.folders(root, case)
    folder.mkdir(parents=True)
    row = run.read_row(run.ORIGINAL, case.base, run.TRAIN)
    row.update(gin_learn.job_meta(case, commit))
    row["card"] = 0
    for w in row["windows"]:
        w[0] = 0
    # 仅模拟序列化的检查点结构，不加载任何真实权重。
    selected = {"placeholder": torch.arange(3.)}
    torch.save(selected, folder / "best.pt")
    torch.save(dict(done=True, history=row["history"], selected_epoch=row["selected_epoch"],
                    elapsed=row["elapsed_seconds"], windows=row["windows"], peak=row["peak_bytes"],
                    shuffle=row["shuffle"], meta=gin_learn.job_meta(case, commit), best=selected),
               folder / "last.pt")
    row.update(weights_sha256=run.sha256(folder / "best.pt"), weights_file=f"models/{case.key}/best.pt")
    save(path, row)
    count = validation_count(row["val_score"])
    stats = dict(n=1, mean=.125, rms=.125, silent=0, saturated=0,
                 histogram=[0, 1, 0, 0, 0, 0, 0, 0, 0])
    acts = dict(graphs=512, layers={str(i): stats for i in range(21)},
                blocks={str(i): {"output": 1.} for i in range(5)})
    probe = dict(**run.identity(commit, case, row), card=0,
                 last_sha256=run.sha256(folder / "last.pt"), start_ns=1, end_ns=2,
                 train=dict(n=45000, correct=28000, ce=1., confidence=.6, logit_rms=2.),
                 val=dict(n=5000, **bits(count+delta), ce=1.1, confidence=.5, logit_rms=2.),
                 activities=acts)
    check = root / "probes" / path.name
    save(check, probe)
    if delta:
        passes = [dict(index=i, max_change=1.e-6, logits=hashlib.sha256(str(i).encode()).hexdigest(),
                       inputs="a"*64, **bits(count+(i%2)*delta)) for i in range(1, 11)]
        event = dict(mode="original", commit=commit, card=0, key=case.key,
                     last_sha256=probe["last_sha256"], weights_sha256=probe["weights_sha256"],
                     probe=run.sha256(check), passes=passes, state_unchanged=True)
        save(root / "replays" / check.name, event)
    before = snapshot()
    for module, name in ((run, "measure"), (run, "repeat"), (run.guard, "write_record"),
                         (gin_learn, "epoch_pass"), (gin_learn, "loaders")):
        monkeypatch.setattr(module, name, forbidden)
    device = torch.device("cpu")
    for card in (0, 1):
        run.learn(case, root, commit, device, card, None, build=forbidden)
        run.probe(tmp_path, root, case, commit, card, device, None)
    assert before == snapshot()
    assert run.read(check)["card"] == run.read(path)["card"] == 0
