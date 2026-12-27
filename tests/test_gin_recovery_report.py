"""停机与续接必须明确列示，模拟两份双窗和一份只收尾。"""
import sys
import time

import pytest
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))
import gin_recovery as r
import report_gin_dose as report
from direct_export import read
from direct_guard import write_record


def test_acknowledge_interruption(tmp_path):
    tree = tmp_path/"records"
    commit = read(r.PLAN.parent/"04j-recovery-reviewed.json")["commit"]
    stamp = r.incident(commit, max(time.time_ns(), int(r.witness()["exit_ns"])+1))
    write_record(tree/"incident.json", stamp)
    bind = r.binding(tree, commit)
    for name in ("frozen", "seal"):
        write_record(tree/(name+".json"), bind)
    receipt = dict(**bind, first_exit=1, exit=0, resume_exit=0, commit=r.ORIGINAL)
    write_record(tmp_path/"receipt.json", receipt)
    for rank, job in enumerate(r.JOBS):
        done = rank == 1
        start = stamp["start_ns"]
        state = dict(history=[{}], shuffle=["s"], windows=[[0, 1, 2]], done=done, peak=3, elapsed=4.)
        info = r.receipt(state, stamp, job)
        row = dict(key=job.key, recovery=info, commit=r.ORIGINAL, card=0, peak_bytes=3,
                   last_sha256=info["pre_resume_last_sha256"] if done else "1"*64,
                   elapsed_seconds=4. if done else 5., epochs=1 if done else 2,
                   windows=state["windows"]+([] if done else [[0, start+1, start+2]]),
                   history=[{}]*(1 if done else 2), shuffle=["s"]*(1 if done else 2))
        write_record(tree/"training"/(job.key+".json"), row)
    data = report.recovery_info(tmp_path)
    assert [job["added_epochs"] for job in data["jobs"]] == [1, 0, 1]
    doc = report.recovery_note(dict(recovery=data))
    assert "仅收尾" in doc and doc.count("](records/training/") == 3 and commit in doc
    assert report.recovery_note({}) == ""
    write_record(tmp_path/"receipt.json", dict(receipt, first_exit=0), update=True)
    with pytest.raises(ValueError):
        report.recovery_info(tmp_path)
