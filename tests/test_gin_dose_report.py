"""只在 pytest 临时目录构造合成记录，验证 04j 的清单、计分方向和中文表格。"""
import json
import sys

import numpy as np
import pytest
from conftest import ROOT

sys.path.insert(0, str(ROOT/"scripts"))
import gin_dose as d
import gin_dose_audit as audit
import gin_dose_budget as budget
import gin_dose_stats as stats
import report_gin_dose as report
from direct_export import read
from gin_dose_data import SIZES, SPLIT
from gin_fair import EVIDENCE, INPUT_SHA
from gin_learn import job_meta
from gin_mech_probe import packed_bits
from gin_noise_sources import lf
from gin_study import content_hash


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as fp:
        json.dump(value, fp)


def fixture(folder, include, *, commit="f"*40, initial=None, patch=None):
    """两个极端矩阵分别覆盖全部唯一和最大复用，校验过程不依赖正式结果目录。"""
    root = folder/"records"
    reference = initial or {}
    if reference:
        # 在合成前批中模拟三份均在终轮写盘后中断。只替换测试数据的证据锚点。
        import gin_recovery as recovery
        from gin_fit import RECOVERY
        anchor = recovery.witness()
        anchor["last"] = {key: "b"*64 for key in recovery.KEYS}
        anchor["failed_ns"] = str(43200*10**9+4)
        anchor["exit_ns"] = str(43200*10**9+6)
        patch.setattr(recovery, "witness", lambda: anchor)
        stamp = recovery.incident(RECOVERY, 43200*10**9+8)
    write(folder/"approval.json", dict(commit=commit, plan_commit=d.LOCK))
    obs = [dict(arch=a, side=s, lanes=n, card=c, train_seconds=n*.5, val_seconds=n*.1,
                peak=n*2**30) for c in (0, 1) for a, s, n in budget.cases()]
    if not include:
        cost = budget.estimate(obs)
        scale = (budget.HOURS-budget.RESERVE)/(
            (cost["full_wall"]+cost["reduced_wall"])/2-budget.RESERVE)
        for item in obs:
            item["train_seconds"] *= scale
            item["val_seconds"] *= scale
    for card in (0, 1):
        write(root/f"profile{card}.json", dict(commit=commit, card=card,
              measured=[r for r in obs if r["card"] == card]))
    plan = audit.budget(root, commit)
    assert plan["feasible"] and plan["include_temp"] == include
    write(root/"budget.json", plan)
    evidence = read(EVIDENCE)
    sources = {item["split"]: item["file"] for item in evidence["splits"]}
    splits = {k: dict(count=n, source=sources["val" if k == "V" else "train"], file="c"*64,
                      indices="d"*64, input="e"*64, nodes=n*2, edges=n) for k, n in SIZES.items()}
    reg = dict(budget=content_hash(plan), commit=commit, plan=d.PLAN_SHA, plan_commit=d.LOCK,
               versions=evidence["versions"], start_ns=1,
               data=dict(seed=SPLIT, evidence=INPUT_SHA, splits=splits))
    write(root/"registration.json", reg)

    def row(j, score):
        card = (j.seed-1) % 2
        history = [dict(epoch=1, lr=j.config().lr, train_loss=1., val_loss=1.,
                        train_score=50., val_score=score/50, train_seconds=43000., val_seconds=200.)]
        r = dict(**job_meta(j, commit), weights_file=f"models/{j.key}/best.pt", peak_bytes=1,
                 epochs=1, history=history, selected_epoch=1, elapsed_seconds=43200.,
                 val_score=score/50, card=card, parameters=1, device="NVIDIA RTX 6000D",
                 init=reference.get(str(j.seed), {}).get("common", "a"*64),
                 last_sha256="b"*64, weights_sha256=content_hash(j.key),
                 registration=content_hash(reg), inner_split=SPLIT, versions=reg["versions"],
                 windows=[[card, 2, 43200*10**9+2]], shuffle=["d"*64])
        if reference and j.key in recovery.KEYS:
            state = dict(history=history, shuffle=r["shuffle"], windows=r["windows"],
                         elapsed=43200., peak=1, done=True)
            r["recovery"] = recovery.receipt(state, stamp, j)
        write(root/"training"/(j.key+".json"), r)
        return r

    for j in d.base_jobs():
        row(j, 2800 + 10*int(not include and (j.lr_milli, j.l2_1e4) == d.COMMON))
    base = audit.after_base(root, commit)
    write(root/"base.json", base)
    for j in d.screen_jobs(base["gcn"]):
        winner = (30 if j.kind == "a" else 20) if j.family == "gin" else (20 if j.kind == "a" else 10)
        extra = (60-abs(winner-j.percent)) if reference else j.percent
        row(j, 2800 + extra*int(include))
    panel = audit.after_screen(root, commit)
    write(root/"panel.json", panel)
    chosen = panel["chosen"]
    assert set(chosen["doses"].values()) == ({10, 20, 30} if reference else {50 if include else 0})
    jobs = d.confirm_jobs(chosen)
    rows = {}
    for j in jobs:
        r = rows[j.key] = row(j, 2700)
        write(root/"reload"/(j.key+".json"), dict(key=j.key, training=content_hash(r),
              weights=r["weights_sha256"], epoch=1, val=2700, train=36000, card=r["card"]))
    if reference:
        for tag, directory in (("top", "."), ("train", "training"), ("reload", "reload")):
            entries = {f.relative_to(root).as_posix(): lf(f) for f in (root/directory).glob("*.json")
                       if f.stem not in recovery.KEYS}
            anchor[tag] = recovery.group(entries)
        write(root/"incident.json", stamp)
    frozen = dict(**audit.freeze(root, commit), frozen_ns=43201*10**9)
    write(root/"frozen.json", frozen)
    for j in jobs:
        r = rows[j.key]
        entry = dict(key=j.key, frozen=content_hash(frozen), training=content_hash(r),
                     weights=r["weights_sha256"], epoch=1, card=r["card"], start_ns=43202*10**9)
        write(root/"opened"/(j.key+".json"), entry)
        count = 2600 + (j.seed-911) + int(j.kind == "s")*(100 if j.family == "gin" else 50)
        value = dict(**entry, correct=count, bitmap=packed_bits(np.arange(5000) < count),
                     done_ns=43203*10**9)
        write(root/"holdout"/(j.key+".json"), value)
    write(root/"seal.json", audit.finish(root, commit))
    write(folder/"receipt.json", dict(commit=commit, seal=lf(root/"seal.json"),
                                     frozen=lf(root/"frozen.json"), exit=0))
    return root


@pytest.mark.parametrize("include", (True, False))
def test_sealed_report(tmp_path, monkeypatch, include):
    records = fixture(tmp_path, include)
    original = stats.analyze
    monkeypatch.setattr(stats, "analyze", lambda *args: original(*args, draws=32))
    compute = lambda: stats.compute(tmp_path, tmp_path/"approval.json")
    result = compute()
    assert result["count"] == 58 + (96 if include else 48)
    assert result["unique_confirm"] == result["count"]-58
    assert result["tests"][0]["delta"] == -2.
    assert result["tests"][1]["delta"] == 2.
    assert result["tests"][10]["delta"] == 1.  # (Sp−Ap)GIN − (Sp−Ap)GCN
    assert result["tests"][11]["shared"] != include
    assert ("missing" in result["tests"][3]) != include
    monkeypatch.setattr(report, "REPORT", tmp_path)
    monkeypatch.setattr(report, "compute", lambda: result)
    monkeypatch.setattr(sys, "argv", ["report_gin_dose.py"])
    report.main()
    with pytest.raises(FileExistsError):
        report.main()
    monkeypatch.setattr(sys, "argv", ["report_gin_dose.py", "--check"])
    report.main()
    summary = (tmp_path/"summary.md").read_text(encoding="utf8")
    manifest = (tmp_path/"runs.md").read_text(encoding="utf8")
    assert "Welch 95%" in summary and "−2.000" in summary and "+2.000" in summary
    assert ("这是同一个对照" in summary) != include
    assert ("预检未纳入" in summary) != include
    assert manifest.count("](records/training/") == result["count"]
    assert manifest.count("](records/holdout/") == result["unique_confirm"]
    # 换掉一份位图对应的正确数，或多放一份未登记结果，都应在区间计算前被拒绝。
    monkeypatch.setattr(stats, "analyze", lambda *a: pytest.fail("未核验就统计"))
    path = next((records/"holdout").glob("*.json"))
    old = path.read_bytes()
    path.write_text(json.dumps(dict(read(path), correct=-1)), encoding="utf8")
    with pytest.raises(ValueError, match="H 证据不符"):
        compute()
    path.write_bytes(old)
    write(records/"extra.json", {})
    with pytest.raises(ValueError, match="落盘清单不一致"):
        compute()
