"""05a 正式留出件数下的合成评分压力测试。没有读取任何数据包或模型。"""
import json
import resource
import time

import numpy as np

from forum_metrics import ORDER, FIXED, score_all

tick = time.monotonic()
rng = np.random.Generator(np.random.PCG64(31291))
weeks = rng.integers(47, size=40275)
y = (rng.random(len(weeks)) < .14).astype(np.uint8)
curves = {m: [(np.round(rng.random(len(weeks)), 3), .4) for _ in range(1 if m in FIXED else 8)] for m in ORDER}
assert sum(len(a) for a in curves.values()) == 90
results, stats = score_all(y, weeks, curves, "balanced")
assert len(stats["week_bins"]) == 47 and len(results["sensitivity"]["week_bins"]) == 12
assert results["main"]["draws"] == results["sensitivity"]["draws"] == 50000
assert len(results["main"]["contrasts"]) == 12
print(json.dumps(dict(n=len(y), weeks=len(stats["week_bins"]), draws=results["main"]["draws"],
                      predictions=90, wall_seconds=time.monotonic()-tick,
                      peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)))
