"""调参独立计费按同卡时段并集。"""

import pytest

from conftest import ROOT


@pytest.fixture
def usage(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts"))
    import direct_usage

    return direct_usage


def test_concurrent_card_occupancy(usage):
    rows = {k: dict(trials={"a": dict(epochs=3), "b": dict(epochs=2)}, selected={"kind": "IF"})
            for k in ("a", "b")}
    speeds = [dict(config_path=f"configs/{k}.json", joint=dict(mean_seconds=2.5)) for k in rows]
    times = [dict(queue=k, card=c, begin=t, end=u) for k, c, t, u in
             (("a", 1, 0, 10), ("b", 1, 1, 9), ("assist1", 0, 3, 6),
              ("assist2", 0, 2, 5), ("assist3", 0, 8, 13))]
    r = usage.accounting(times, rows, speeds)
    assert r["cards"]["0"]["spans"] == [[2, 6], [8, 13]]
    assert r["occupied_seconds"] == 19 and r["wall_seconds"] == 13
    assert r["candidates"] == 4 and r["epochs"] == 10 and r["if_equivalent_seconds"] == 25.
    with pytest.raises(ValueError):
        usage.accounting(times[1:], rows, speeds)
    with pytest.raises(ValueError):
        usage.accounting(times + [times[4]], rows, speeds)
    rows["a"]["selected"] = None
    with pytest.raises(ValueError):
        usage.accounting(times, rows, speeds)


def test_usage_edges(usage):
    assert usage.union([(1, 3), (0, 1), (2, 4), (7, 9)]) == [[0, 4], [7, 9]]
    assert usage.union([]) == []
    for item in ((-1, 5), (1.1, 3), (3, 3), (5, 1)):
        with pytest.raises(ValueError):
            usage.union([item])
