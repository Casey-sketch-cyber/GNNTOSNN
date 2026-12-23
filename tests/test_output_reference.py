"""一遍完整的合成双路选择，另测遇到并列与目标不符时停止。"""
from copy import deepcopy

import pytest
import torch

from conftest import ROOT, make_model, small_batch
from gnn2snn.convert.output_search import (ARMS, BUDGET, SITES, calibrate, materialize, replay,
                                           run)


def test_two_full_searches(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    from verify_output import check_trace, verify
    import receiver_reference

    def forbidden(*args, **kwargs):
        raise AssertionError("不能调用 03e 选档")

    monkeypatch.setattr(receiver_reference, "search", forbidden)
    model = make_model("mnist-sp", "gin").double().eval()
    state = deepcopy(model.state_dict())
    cal, debug = small_batch("mnist-sp"), small_batch("mnist-sp")
    debug.x = debug.x*.9+.01
    original = {k: torch.rand(model.cfg.width, dtype=torch.float).double()+.01 for k in SITES}
    plans, info = verify(model, cal, [debug, debug], original)
    assert info["teacher_max"] <= 1e-10
    for arm in ARMS:
        actual, other = [info[k]["arms"][arm] for k in ("cal", "reference")]
        assert len(actual["costs"]) == len(other["costs"]) == BUDGET.get(arm, 0)
        assert replay(arm, other) == replay(arm, actual) == plans[arm]["choice"]
        stats = info["arms"][arm]
        assert stats["equal_counts"] and stats["equal_tables"]
        assert stats["positions"] == 2*stats["cal_positions"] == debug.num_nodes*model.cfg.width*16
        assert all(v <= 1e-10 for k, v in stats.items() if k.endswith("_max"))
        assert stats["scores"].keys() == {"E", "cE", "H"}
    assert all(torch.equal(v, state[k]) for k, v in model.state_dict().items())
    assert not any(m._forward_hooks for m in model.modules())
    changed = deepcopy(other)
    changed["moves"][1][-1] += 1
    with pytest.raises(ValueError, match="选档"):
        check_trace(actual, changed, plans["E"], plans["E"])
    bad = deepcopy(other)
    bad["costs"][2] += 1e-9
    with pytest.raises(ValueError, match="候选"):
        check_trace(actual, bad, plans["E"], plans["E"])
    bad = dict(plans["E"], offset=plans["E"]["offset"]+.001)
    with pytest.raises(ValueError, match="超差"):
        check_trace(actual, other, plans["E"], bad)
    cal.y = torch.arange(cal.num_graphs)
    with pytest.raises(ValueError, match="标签"):
        verify(model, cal, [debug], original)
    with pytest.raises(ValueError, match="标签"):
        calibrate(model, cal, original)
    with pytest.raises(ValueError, match="标签"):
        run(model, cal, *materialize(original, plans["E"]["choice"]))
