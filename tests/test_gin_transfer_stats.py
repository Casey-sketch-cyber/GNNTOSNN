"""对迁移判据的正例、反例、失训和数值降级做合成检查。"""
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture(scope="module")
def stats():
    with pytest.MonkeyPatch.context() as patch:
        patch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
        import gin_transfer_stats
        yield gin_transfer_stats


def vectors(a=3500, s=3355, anorm=3505, snorm=3600):
    counts = {"a": a, "s": s, "anorm": anorm, "snorm": snorm}
    official = {k: [v]*5 for k, v in counts.items()}
    hits = {k: np.tile(np.arange(5000) < v, (5, 1)) for k, v in counts.items()}
    bounds = {k: (x.copy(), x.copy()) for k, x in hits.items()}
    trains = {k: [35000]*5 for k in counts}
    return hits, trains, official, bounds


def test_double_win_and_small_gain(stats):
    assert stats.TAILS["adjusted"] == .00625
    items = stats.calculate(*vectors(), draws=500)
    assert [i["delta"] for i in items] == [4.9, 4.8, 2., 1.9]
    assert all(r["verdict"] == "supported" for r in items)
    assert stats.overall(items) == "both"
    assert [r["seed"] for r in items] == list(range(40501, 40505))
    close = stats.calculate(*vectors(snorm=3450), draws=500)
    assert close[0]["verdict"] == "supported" and stats.overall(close) == "excluded"
    revised = stats.calculate(*vectors(anorm=3600, snorm=3600), draws=500)
    assert revised[2]["verdict"] == "supported"
    assert stats.overall(revised) == "excluded"
    loss = stats.calculate(*vectors(anorm=3300, snorm=3380), draws=500)
    assert loss[1]["delta"] > 1.448 and loss[1]["gain"] == .5
    assert loss[1]["verdict"] != "supported"


def test_untrained_new_comparators(stats):
    hits, trains, official, bounds = vectors(anorm=3355, snorm=3450)
    trains["anorm"] = [32750]*5
    tests = stats.calculate(hits, trains, official, bounds, draws=500)
    assert tests[1]["flagged"] == tests[3]["flagged"] == ["anorm"]
    assert tests[1]["verdict"] == tests[3]["verdict"] == "unclear"
    assert tests[2]["verdict"] == "behind" and stats.overall(tests) == "excluded"
    hits, trains, official, bounds = vectors(snorm=3255)
    trains["snorm"] = [32000]*5
    tests = stats.calculate(hits, trains, official, bounds, draws=500)
    assert all(x["flagged"] == ["snorm"] and x["verdict"] == "unclear" for x in tests)
    assert stats.overall(tests) == "unclear"


def test_cautious_rule_and_initial_bits(stats):
    assert stats.agreement(["below", "behind", "behind"]) == "below"
    assert stats.agreement(["supported", "unclear", "supported"]) == "unclear"
    assert stats.agreement(["below", "supported", "supported"]) == "unclear"
    hits, trains, official, bounds = vectors(anorm=3400, snorm=3428)
    hits["snorm"][0, 3427] = False
    bounds["snorm"][0][0, 3427] = False
    tests = stats.calculate(hits, trains, official, bounds, draws=500)
    assert tests[0]["delta"] == 1.46
    assert tests[0]["first_probe_delta"] == pytest.approx(1.456)
    assert tests[1]["initial_verdict"] == "supported"
    assert tests[1]["sensitivity"]["uniform"]["gain"] == 1.42
    assert tests[1]["sensitivity"]["envelope"]["gain"] == 1.456
    assert tests[1]["verdict"] == "unclear"


def test_zero_weight_control_does_not_change_variance(stats):
    import gin_mech_stats as base
    values = vectors()
    base_vals = np.arange(3500, 3505)
    for key, vals in zip(("a", "snorm"), (base_vals, base_vals + 100)):
        values[2][key] = vals
        values[0][key] = np.arange(5000)[None, :] < vals[:, None]
        values[3][key] = (values[0][key], values[0][key])
    r = stats.calculate(*values, draws=128)[2]
    plain = {"a": base_vals/50, "snorm": (base_vals+100)/50}
    welch, paired = base.analytic(2., plain, {"snorm": 1, "a": -1}, stats.TAILS)
    assert r["welch"] == welch and r["paired"] == paired
    assert r["welch"]["adjusted"][0] > 0
