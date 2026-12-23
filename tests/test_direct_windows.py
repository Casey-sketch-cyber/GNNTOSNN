"""核对旧速度对照的原始文件和队列区间，避免用共享卡速度替代成本。"""
import hashlib
import json
from pathlib import Path
from statistics import median


def test_original_speed_windows():
    root = Path("results/direct")

    def read(name):
        return json.loads((root / name).read_bytes())

    def digest(item):
        b = (json.dumps(item, indent=2, allow_nan=False) + "\n").encode()
        return hashlib.sha256(b).hexdigest()

    ctx, speeds, trials = read("speed-windows.json"), read("speed.json"), read("tuning.json")
    windows = ctx["speed_windows"]
    assert len(windows) == len(speeds) == len(set(w["case"] for w in windows)) == 8
    assert sorted(w["index"] for w in windows) == list(range(8))
    assert min(w["begin"] for w in windows) == 0
    for w in windows:
        r, = (s for s in speeds if s["config_path"] == "configs/" + w["case"] + ".json")
        assert r["commit"] == ctx["commit"] and digest(r) == w["sha256"]
        assert sum(sum(r[k]["seconds"]) for k in ("joint", "prototype")) <= w["end"]-w["begin"]+1
    points = {w["begin"] for w in windows}
    assert max(sum(w["begin"] <= t < w["end"] for w in windows) for t in points) == 2
    aux = ctx["auxiliary_windows"]
    assert [a["queue"] for a in aux] == ["assist4", "assist5"]
    assert min(x["end"] for x in aux) - max(x["begin"] for x in aux) == 320
    for w in aux:
        assert w["processes_launched"] == 1
        item = trials[w["case"]]["trials"][w["trial"]]
        assert digest(item) == w["report_sha256"]
        assert median(h["train_seconds"] for h in item["history"]) == w["median_train_seconds"]
