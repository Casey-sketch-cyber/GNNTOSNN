"""服务器合成测试。独立复算只从矩阵和人为生成的公开字段读取。"""
import sys
from copy import deepcopy

import numpy as np
import pytest
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))
import gcn_scale_verify as independent
from gcn_scale import ARMS, PRIOR, jobs
from gcn_scale_probe import NAMES
from gcn_scale_stats import calculate
from report_gcn_scale import aggregate, allowed, public_checks


@pytest.mark.parametrize("case", ["random", "boundaries"])
def test_separate_math(case):
    random = np.random.default_rng(345)
    matrices, counts, values = {}, {}, {}
    for i, name in enumerate((*PRIOR, *ARMS)):
        x = random.integers(2, size=(8, 5000), dtype=np.int8)
        if case == "boundaries":
            x.fill(0)
            n = {"st0": 3350, "st10": 3050, "st20": 3200, "ai20": 3200}.get(name, 3000)
            x[:, :n] = 1
        train = 26500 if name == "at20" else 30000
        val = 2600 if name == "at20" else 3000
        matrices[name] = x
        counts[name] = np.column_stack((np.full(8, train), np.full(8, val), x.sum(1)))
        values[name] = dict(zip("tvh", counts[name].T, strict=True))
    primary = calculate(values, matrices, draws=259)
    independent.verify(primary, matrices, counts, 259)
    primary["tests"][7]["crossed"]["adjusted"][1] += .001
    with pytest.raises(AssertionError):
        independent.verify(primary, matrices, counts, 259)


def test_only_explicit_files_and_layer_counts():
    assert len(allowed()) == 231
    assert not any(f.startswith(("probe", "models", "data", "control")) for f in allowed())
    assert "seal.json" in allowed()
    probes = {}
    for job in jobs():
        continuous = job.kind == "a"
        result = dict(n=512, raw_sd=2., effective_sd=2./job.recipe.output_divisor,
                      norm=3., upper=None if continuous else .5,
                      layers={n: dict(total=100, zero=45, top=None if continuous else 8) for n in NAMES})
        probes[job.key] = dict(result=result, record_hash="c"*64)
    d = dict(commit="a"*40, seal="b"*64, done_ns=999, models=probes)
    trace = dict(epochs=200, best=135, decay=102, first_loss=[2., 2.], best_loss=[1., 1.])
    report = dict(commit=d["commit"], seal=d["seal"],
                  groups={k: dict(traces=[trace]*8) for k in (*PRIOR, *ARMS)})
    out = aggregate(report, d)
    assert out["st0"]["activation_pct"]["head.3"] == {"zero": 45., "top": 8.}
    assert out["ai20"]["upper"] is None and "upper" not in out["s0"]
    for field, value in (("bias", [.1]*10), ("raw_sd", 50.), ("upper", 0.)):
        copy = deepcopy(d)
        copy["models"][jobs()[0].key]["result"][field] = value
        with pytest.raises(ValueError):
            public_checks(copy, report)
