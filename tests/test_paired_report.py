"""全流程模拟封存资料，不使用正式模型或图。"""
import numpy as np
import pytest

from branchpairs.evaluate import limitations
from jointcount.freeze import flags
from jointcount.spec import ALL, HELD, TASKS, seal
from paired_stats import FOUR, anonymous, recover
from report_paired import FILES, publish, reproduce
from synrace.common import NEURAL, count, filehash, record


def bundle(root, study):
    f = study == "05f"
    tasks = TASKS if f else ("D4",)
    splits = HELD if f else FOUR
    rng = np.random.default_rng(5186)
    pre, records, raw, choices = {}, {}, {}, {}
    for task in tasks:
        for b in range(9):
            bag = f"{task}-{b}"
            pick = choices[bag if f else str(b)] = {}
            models = records[bag] = {}
            for alg in ALL:
                n = 512 if b == 8 else 32
                entry = dict(t_size=4*n, v_size=n, limited=False, chosen=7,
                             model_sha="f"*64, valid=n//2, train=n*2, seed=728)
                if alg in NEURAL:
                    pick[alg] = 7
                    entry.update(screen=[dict(grid=i, valid=n//2+i, loss=.8) for i in range(8)],
                                 confirm=[dict(grid=7, valid=n//2, train=n*3, seed=715+j,
                                              reason="patience", best_tick=5, model_sha="e"*64)
                                          for j in range(count(b))])
                models[alg] = entry
                for run in ([f"c{j}" for j in range(count(b))] if alg in NEURAL else ["fixed"]):
                    ans = {}
                    for s in splits:
                        bits = rng.integers(0, 2, (256, 2), dtype=np.uint8)
                        if alg == "gin0":
                            bits[:] = 1
                        elif alg in ("tree", "svm"):
                            bits[:, 1] = 1-bits[:, 0]
                        ans[s] = np.packbits(bits, bitorder="little").tobytes().hex()
                    raw[f"{bag}/{alg}/{run}"] = ans
        pre[task] = dict(distinct=4096, checks=dict(train=dict(pairs=2048, first_wl=int(task[-1]),
                         first_joint=int(task[-1]), first_degree_joint=3, integer=dict(worst_change=0),
                         identical_color_joint=2048, identical_rounded_features=2048,
                         identical_old_histograms=2048, max_abs_marginal_error=0)))
    if f:
        record(root/"witness.json", dict(official_graphs=0, trained=False,
               tasks={t: dict(count=620, architectures=dict(gin0=dict(exact=620))) for t in tasks}))
    data = dict(tasks=pre) if f else dict(task=pre["D4"], witness=dict(gin0=dict(exact=150)))
    sha = seal(root, "prepared", dict(source={}, **data))
    seal(root, "registered", dict(commit="c", source={}, **{"input_sha" if f else "input": sha}))
    stamps = [seal(root, step, dict(commit="c", receipts=["a"]*(n*len(tasks)), choices=choices))
              for step, n in (("screen", 468), ("confirm", 126))]
    fp = seal(root, "frozen", dict(records=records, constraints=(flags if f else limitations)(records),
              predictions=len(raw), source={}, commit="d", fit="c", input=sha,
              screened=stamps[0], confirmed=stamps[1], fits=558*len(tasks),
              classic_grids=7848 if f else 2340))
    release = dict(commit="d", models=len(raw), blind=sha, frozen=fp)
    seal(root, "release", release)
    final = seal(root, "predicted", dict(**release, sha256=dict.fromkeys(raw, "z"),
                                        locked=True, samples=1536*len(raw)))
    seal(root, "scored", dict(commit="d", locked=True, prediction_sha=final, indicators=raw))
    assert anonymous(recover(anonymous(raw))) == anonymous(raw)
    assert all(filehash(root/(k+".json")) for k in FILES)


@pytest.mark.parametrize("study", ("05f", "05g"))
def test_roundtrip(tmp_path, monkeypatch, study):
    monkeypatch.setattr("report_paired.input_lock", lambda path: None)
    monkeypatch.setattr("report_paired.lock", lambda path: None)
    bundle(tmp_path, study)
    publish(tmp_path, "summary", study)
    reproduce(tmp_path/"export", study)
    with pytest.raises(ValueError):
        publish(tmp_path, "summary", study)
    csv = tmp_path/"export/scores.csv"
    csv.chmod(0o600)
    csv.write_bytes(b"broken")
    with pytest.raises(ValueError):
        reproduce(tmp_path/"export", study)
