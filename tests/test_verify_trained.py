"""服务器权重核验，不使用真实数据或持久化实验目录。"""

import json
from pathlib import Path

import pytest
import torch
from test_training import toy_data
from verify_trained import probe, verify

from gnn2snn.config import Config
from gnn2snn.teachers import train
from gnn2snn.teachers.state import sha256


@pytest.mark.parametrize("name", ["mlp", "gin_plus"])
def test_server_verification(name, tmp_path, monkeypatch):
    path = Path(f"configs/mnist-sp/{name}.json")
    cfg = Config.load(path)
    seed = cfg.seeds[0]
    monkeypatch.setattr(Config, "epochs", property(lambda self: 2))
    graphs = toy_data()[:10]
    monkeypatch.setattr(train, "load_split", lambda *args: graphs)
    results = tmp_path / "reports"
    record = train.fit(path, tmp_path, tmp_path, seed, torch.device("cpu"), full=True,
                       results=results)
    args = (path, cfg, seed, record["commit"], results, tmp_path)

    def check():
        return verify(*args, d15=name == "gin_plus")

    model, digest = check()
    assert digest == record["weights_sha256"]
    checks = probe(model)
    assert checks["max_relu_error"] < 1e-8
    assert list(checks["output_error"]) == [64, 256, 1024]

    file = results / cfg.dataset / name / f"seed{seed}.json"
    marker = file.with_suffix(".test-started.tmp")
    marker.touch()
    with pytest.raises(RuntimeError, match="测试标记"):
        check()
    marker.unlink()
    for field, invalid in [("selected_epoch", 3), ("config_sha256", ""), ("weights_file", "../x")]:
        file.write_text(json.dumps({**record, field: invalid}), encoding="utf-8")
        with pytest.raises(ValueError):
            check()
    weights = tmp_path / record["weights_file"]
    file.write_text(json.dumps(record), encoding="utf-8")
    state = torch.load(weights, weights_only=True)
    state["head.0.weight"].add_(1)
    torch.save(state, weights)
    with pytest.raises(ValueError, match="weights_sha256|测试凭据"):
        check()
    file.write_text(json.dumps({**record, "weights_sha256": sha256(weights)}), encoding="utf-8")
    if name == "gin_plus":
        claim = weights.parent / "test-claim.json"
        receipt = json.loads(claim.read_bytes())
        claim.write_text(json.dumps({**receipt, "weights_sha256": sha256(weights)}), encoding="utf-8")
    with pytest.raises(ValueError, match="权重或参数量"):
        check()
