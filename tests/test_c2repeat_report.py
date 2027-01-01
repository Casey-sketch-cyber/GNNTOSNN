import pytest
import torch

from c2repeat import evaluate
from c2repeat.design import ALL, BATCHES, record, uid, where
from c2repeat.metrics import analyze
from c2repeat.prepare import draw
from report_c2repeat import tables, training
from synrace.common import write
from synrace.neural import Net
from synrace.train import state_bytes


def test_full_pair_counts_and_tables():
    scores = {uid(k): "1"*256 for b in BATCHES for k in evaluate.keys(b)}
    scores["0/gcn/c1"] = "2"*256
    flags = {a: {"total": 128, "limited": False} for a in ALL}
    results = analyze(scores, flags)
    assert results["results"]["gcn"]["singles"][0] == .75
    assert results["results"]["gcn"]["pairs"][0] == .50
    selection = {str(i): dict.fromkeys(ALL, 0) for i in BATCHES}
    assert "50.3906" in tables(results)
    assert "|GIN-0|64|" in training(results, selection)


def test_predictor_claim_no_repeat(tmp_path, monkeypatch):
    data, _, _ = draw(0, dict(train=4, valid=4, same=4), testing=True)
    for name in ("blind", "predictions"):
        (tmp_path/name).mkdir()
    fp = tmp_path/"blind"/"0-graphs.json"
    stamp = record(fp, data["graphs"]*64, 0)
    key = 0, "gcn", "c0"
    path = where(tmp_path, key)
    path.parent.mkdir(parents=True)
    torch.manual_seed(91837)
    model = Net("gcn", 0, 2.)
    sha = write(path, state_bytes(model, 2., "gcn", 0, 91837))
    detail = dict(alg="gcn", avg=2., grid=0, seed=91837, model_sha=sha)
    frozen = dict(records={"0": {"gcn": {"confirm": [detail]}}})
    meta = {"batches": {"0": {"files": {"graphs": stamp}}}}
    for k, v in dict(BASE=tmp_path, FROZEN=frozen, META=meta, STAMP="demo").items():
        monkeypatch.setattr(evaluate, k, v, raising=False)
    hashes = evaluate.predict_batch((0, [key]))
    assert len(evaluate.read_prediction(tmp_path, frozen, "demo", key, hashes[uid(key)])) == 512
    assert fp.stat().st_mode & 0o777 == 0
    with pytest.raises(ValueError):
        evaluate.predict_batch((0, [key]))
    with pytest.raises(ValueError):
        evaluate.read_prediction(tmp_path, frozen, "other", key)
