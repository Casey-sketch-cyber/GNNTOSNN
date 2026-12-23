"""合成执行凭证。旧图形状与来源取公开元数据，所有方法均人为复制 A，禁止用于结果。"""
import json
from copy import deepcopy

import pytest
import torch

from conftest import ROOT
from gnn2snn.convert.output_metrics import TERMS
from gnn2snn.convert.output_search import ARMS, METRICS, SITES, ZERO, coordinate
from gnn2snn.output_gate import CASES, SETS

FAKE = "d"*40


def put(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record), encoding="utf8")


def synthetic_lock(nodes, digest):
    score = dict.fromkeys(METRICS, .25)
    arms = {"A": dict(costs=[], moves=[], scores=score, seconds=.1)}
    for a in ARMS[1:]:
        arms[a] = dict(coordinate(a, lambda x: (score, None))[1], seconds=.1)
    tag = dict(choice=[list(x) for x in ZERO], scale_edge=0, timing_edge=0, floored=0,
               offset_l2=0., offset_max=0., offset_sha256="0"*64, codes_sha256="0"*64, theta_sha256=digest)
    return (dict(nodes=nodes, arms=arms, teacher_seconds=.1),
            dict(file_sha256="1"*64, base_sha256=digest, arms=dict.fromkeys(ARMS, tag)))


def proof(root, phase):
    from output_queue import CPU, files

    begin = 10**10 if phase == CPU else 500*10**9
    cpu = phase == CPU
    runtime = dict(phase=phase, device="cpu" if cpu else "cuda", commit=FAKE)
    if not cpu:
        runtime.update(peak_allocated=1, peak_reserved=1)
    put(root/f"runtime-{phase}.json", runtime)
    put(root/f"queue-{phase}.json", dict(phase=phase, commit=FAKE, status="complete", returncode=0,
                                       publication=None, allowance=21600 if cpu else 3600,
                                       seconds=100, start_ns=begin, end_ns=begin+100*10**9,
                                       files=files(root, phase)))


def setup_cpu(root):
    from attribution_io import read
    from output_records import PLAN, PREV, prerequisites, previous, sources

    inputs = {}
    for index, cell in enumerate(SETS):
        r = previous(cell, 41)
        inputs[cell] = {k: r[k] for k in ("indices_sha256", "calibration_sha256", "input_sha256")}
        inputs[cell].update(train_sha256="e"*64, cal_graph_sha256=[x["cal_graph_sha256"] for x in r["rows"]])
        record = read(PREV/f"check-{index}.json")
        cal, lock = synthetic_lock(record["cal_nodes"], "2"*64)
        checks = dict.fromkeys(("cal_score_max", "offset_max", "cal_max", "output_max",
                                "score_max", "trajectory_max"), 0.)
        checks.update(equal_counts=True, equal_tables=True, cal_positions=record["cal_nodes"]*8*110,
                      positions=record["nodes"]*8*110, scores=dict.fromkeys(METRICS, .25),
                      independent_scores=dict.fromkeys(METRICS, .25))
        comparison = dict(cal=cal, reference=cal, teacher_max=0., arms=dict.fromkeys(ARMS, checks),
                          nodes=record["nodes"], graphs=1000)
        record.update(commit=FAKE, spec=PLAN, locked=lock, comparison=comparison, seconds=3.)
        put(root/f"check-{index}.json", record)
    for phase in ("check-gin", "100"):
        put(root/f"preflight-{phase}.json", dict(commit=FAKE, spec=PLAN, inputs=inputs, phase=phase,
                                                teachers=sources(), seconds=1.))
    proof(root, "check-gin")
    return prerequisites(root, FAKE)


def setup_gpu(root, hashes):
    from attribution_io import output
    from output_calibration import pair_path
    from output_records import PLAN, previous
    from output_seal import selections
    from receiver_io import save_once
    from gnn2snn.teachers.state import sha256

    evaluations = []
    for cell, seed in CASES:
        r = previous(cell, seed)
        r.update(commit=FAKE, spec=PLAN, checks=hashes, seconds=4.)
        rows = []
        for entry in r["rows"]:
            cal, lock = synthetic_lock(entry["cal"]["nodes"], entry["locked"]["theta_sha256"])
            keys = ("c", "q", "source", "cal_graph_sha256")
            rows.append(dict(**{k: entry[k] for k in keys}, cal=cal, locked=lock, offset_delta=0.))
        put(output(root, "selection", cell, seed), dict(r, rows=rows))
        for i, entry in enumerate(r["rows"]):
            a = entry["arms"]["A"]
            for layer in a["layers"].values():
                layer.update(dict.fromkeys((*TERMS, "total2"), 0.))
            a.update(H=sum(a["layers"][k]["error"] for k in SITES)/8, measurement_seconds=.001)
            gap = None
            if seed == 41 and i == 0:
                g = dict(choice_differences=0, offset_max=0., H=a["H"]-.25,
                         E=a["score"]["error"]-.25, cE=a["score"]["centered_error"]-.25)
                gap = dict.fromkeys(ARMS, g)
            path = pair_path(root, "100", cell, seed, i)
            r["rows"][i] = dict(c=i, source=entry["source"], cal_graph_sha256=entry["cal_graph_sha256"],
                                shape=entry["shape"], receiver_lock=entry["locked"]["file_sha256"],
                                locked=rows[i]["locked"], gap=gap, seconds=.25, legacy_offset=a["score"],
                                archive=entry["archive"], receiver=a["score"], arms=dict.fromkeys(ARMS, a),
                                pairs_sha256=save_once(path, torch.zeros(1000, 5, dtype=torch.int8)))
        evaluations.append(r)
    put(root/"sealed.json", selections(root, FAKE, hashes)[1])
    for rec in evaluations:
        put(output(root, "100", rec["cell"], rec["seed"]),
            dict(rec, seal_sha256=sha256(root/"sealed.json")))
    proof(root, "100")


def test_synthetic_end_to_end_and_tampering(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT/"scripts"))
    monkeypatch.chdir(ROOT)
    from attribution_io import output, read
    from audit_output import public, release
    from output_queue import checked
    from output_records import check_comparison
    from output_seal import sealed

    hashes = setup_cpu(tmp_path)
    cpu = read(tmp_path/"check-0.json")
    for key, val in (("positions", 1), ("output_max", 1.1e-10), ("equal_counts", False)):
        ver = deepcopy(cpu["comparison"])
        ver["arms"]["S"][key] = val
        with pytest.raises(ValueError):
            check_comparison(ver, cpu["locked"], 110)
    setup_gpu(tmp_path, hashes)
    records, gate = public(tmp_path, FAKE, "100", build=True)
    from report_output import report
    summary = report(tmp_path, records, gate)
    # 所有候选恰与本轮 A 相同。换历史 A 会改变部分严格不等式，必须未定。
    assert not gate["stable"] and "未定" in summary and "不启动确认" in summary
    from report_output import conclusion
    stable_negative = conclusion(dict(gate, stable=True))
    assert "第 6 次未获支持" in stable_negative and "101 为空" in stable_negative
    assert "40,584" in summary and "Sα" in summary and "2取整×时序" in summary
    assert not gate["trigger"] and len(records) == 8
    with pytest.raises(ValueError, match="未全过"):
        release(tmp_path, FAKE, "9"*40)
    with pytest.raises(ValueError, match="禁止确认"):
        public(tmp_path, FAKE, "101")
    with pytest.raises(FileExistsError):
        public(tmp_path, FAKE, "100", build=True)
    path = output(tmp_path, "selection", *CASES[0])
    row = read(path)
    row["rows"][0]["cal"]["arms"]["H"]["moves"][1][2] = 4
    put(path, row)
    with pytest.raises(ValueError):
        sealed(tmp_path, FAKE, hashes)
    with pytest.raises(ValueError):
        checked(tmp_path, "100", FAKE)
