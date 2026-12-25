"""04f 汇总表只用合成记录覆盖所有分支，不读取真实评测。"""
import json
from pathlib import Path

import numpy as np

def test_full_summary_layout(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import gin_mechanism as study
    import report_gin_mechanism as report
    fake, groups = {}, {f: {} for f in report.FAMILY}
    for c in study.cases():
        bit = dict(correct=2500, ce=1., confidence=.5, logit_rms=2.)
        rec = dict(train=dict(bit, correct=27000), val=bit,
                   activities=dict(layers={"head": dict(n=10, silent=4, rms=.2,
                                                        histogram=[4, 1, 5, 0, 0, 0, 0, 0, 0],
                                                        saturated=0)},
                                   blocks={str(c.config().layers - 1): {"output": 1.}}))
        history = [dict(train_loss=1., train_score=60., val_score=50.) for _ in range(10)]
        row = dict(val_score=50., history=history, selected_epoch=1, epochs=10, key=c.key)
        fake[c.key] = (c, row, rec)
    for c, r, d in fake.values():
        if c.variant not in groups[c.family]:
            matches = [z for z in fake.values()
                       if z[0].variant == c.variant and z[0].family == c.family]
            groups[c.family][c.variant] = report.summarize(matches)
    table = report.activity_table(fake)
    assert table["gin"]["a"]["head"]["n"] == 60
    assert table["plus"]["s"]["head"]["silent"] == 40
    bits = {k: np.zeros((6, 5000), np.uint8) for k in ("a", "s", "ad10", "sd10")}
    bits["ad10"][:, :300] = 1
    checks = [report.evaluate(1, bits, {k: [30000]*6 for k in bits}, draws=128)]
    summary = dict(totals=dict(anchors=22, new=170, epochs=1000),
                   tests=checks, rechecks={"example": dict(delta=-1, replay=[0]*10, disputed=1)},
                   groups=groups, activities=table, excluded=[], secondary=report.secondary(groups, fake))
    json.dumps(summary, allow_nan=False)
    md = report.markdown(summary)
    assert "每次 ±1 张" in md and "replays/example.json" in md and "支持大幅追回" in md
    assert all(c.variant in md for c in study.cases())
    assert report.runs(fake).count("](probes/") == 192
