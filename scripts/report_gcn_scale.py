"""04m 已封存结果的白名单导出和离线复算。只处理 JSON，不打开图和权重。"""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import math
import os
from pathlib import Path
import shutil
from statistics import mean
import subprocess
import tarfile

import gcn_scale_audit as audit
import gcn_scale_probe as probe
import gcn_scale_stats as stats
import gcn_scale_verify as second
from direct_export import read
from direct_guard import personal_dir, write_record
from gcn_scale import ARMS, LOCK, NEW, REPORT, SEAL, jobs
from gin_noise import require
from gin_noise_sources import lf
from gnn2snn.teachers.state import revision

APPROVAL = Path("tasks/04m-reviewed.json")


def allowed():
    return ({k+".json" for k in (*audit.TOP, "frozen", "seal")} |
            {f"{folder}/{j.key}.json" for j in jobs()
             for folder in ("training", "reload", "opened", "holdout")})


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp(ns):
    return datetime.fromtimestamp(ns/1e9, tz=timezone.utc).isoformat(timespec="seconds")


def public_checks(d, report):
    require(set(d) == {"commit", "seal", "done_ns", "models"} and d["commit"] == report["commit"]
            and d["seal"] == report["seal"] and set(d["models"]) == {j.key for j in jobs()},
            "诊断与封存不符")
    for job in jobs():
        item = d["models"][job.key]
        r = item["result"]
        require(set(item) == {"result", "record_hash"}
                and set(r) == {"n", "raw_sd", "effective_sd", "norm", "upper", "layers"}
                and r["n"] == 512 and tuple(r["layers"]) == probe.NAMES, "诊断白名单不符")
        require(all(math.isfinite(r[k]) and r[k] >= 0 for k in ("raw_sd", "effective_sd", "norm"))
                and math.isclose(r["raw_sd"]/job.recipe.output_divisor, r["effective_sd"],
                                 rel_tol=1e-5, abs_tol=1e-8), "诊断尺度不符")
        if job.kind == "a":
            require(r["upper"] is None, "ReLU 上界应为空")
        else:
            require(r["upper"] >= r["effective_sd"]-1e-6 and math.isfinite(r["upper"]), "上界不符")
        for k, v in r["layers"].items():
            require(set(v) == {"zero", "total", "top"} and 0 <= v["zero"] <= v["total"]
                    and v["total"] > 0 and ((v["top"] is None) if job.kind == "a"
                                          else 0 <= v["top"] <= v["total"]-v["zero"]), k+" 计数不符")


def aggregate(report, d):
    public_checks(d, report)
    by_tag = defaultdict(list)
    for j in jobs():
        by_tag[j.recipe.tag].append(d["models"][j.key]["result"])
    out = {}
    for tag, g in report["groups"].items():
        trace = g["traces"]
        require(len(trace) == 8, "编号不足")
        r = {"epochs": [x["epochs"] for x in trace], "selected": [x["best"] for x in trace],
             "first_lr_drop": [x["decay"] for x in trace]}
        for part in ("first_loss", "best_loss"):
            r[part] = [mean(x[part][i] for x in trace) for i in (0, 1)]
        out[tag] = r
        if tag not in ARMS:
            continue
        items = by_tag[tag]
        require(len(items) == 8, "诊断编号不足")
        for k in ("raw_sd", "effective_sd", "norm", "upper"):
            r[k] = None if items[0][k] is None else mean(x[k] for x in items)
        r["activation_pct"] = {}
        for name in probe.NAMES:
            counts = [x["layers"][name] for x in items]
            require(len(set(c["total"] for c in counts)) == 1, "同层统计基数不同")
            r["activation_pct"][name] = {
                k: None if counts[0][k] is None else 100*mean(c[k]/c["total"] for c in counts)
                for k in ("zero", "top")}
    return out


def independent(root, report):
    matrices, counts = second.from_files(root, report)
    second.verify(report, matrices, counts)
    return dict(groups=len(counts), rows=sum(len(c) for c in counts.values()), images=5000,
                comparisons=len(report["tests"]), repeats=50000,
                result="通过位图、均值、配对差、两类区间、失训保护与合取复核")


def collect():
    """导出时只读用户的原服务器目录。接收机复核压缩包指纹后再提取白名单。"""
    app = read(APPROVAL)
    c = app["commit"]
    require(app["plan_commit"] == LOCK and app["prior_seal"] == SEAL, "审批版本不符")
    for name in ("scripts/gcn_scale.py", "scripts/gcn_scale_stats.py", "scripts/gcn_scale_probe.py",
                 "scripts/gcn_scale_audit.py", "scripts/gcn_scale_budget.py", "scripts/run_gcn_scale.py"):
        subprocess.run(["git", "diff", "--quiet", c, "--", name], check=True)
    source = personal_dir()/NEW
    work = personal_dir()/(NEW+"-work")
    for parent in (source, work):
        require(parent.resolve(strict=True) == parent and parent.stat().st_uid == os.getuid()
                and parent.stat().st_mode & 0o777 == 0o700, "非个人运行目录")
    require(not any((source/f).exists() for f in ("failed", "diagnostic_failed")), "有异常标记")
    require(all((work/"logs"/f"m{phase}-{c[:10]}.exit").read_text().strip() == "0"
                for phase in ("profile", "train", "holdout", "diagnose")), "阶段未正常退出")
    seal = read(source/"seal.json")
    require(seal == audit.finish(source, c) and set(seal["files"])|{"seal.json"} == allowed()
            and seal["count"] == 56 and len(allowed()) == 231, "文件清单与复算不符")
    diagnostics = read(source/"diagnostics.json")
    require(diagnostics == probe.finish(source, c), "诊断不完整")
    for stem, sha in app["profile_sha256"].items():
        require(lf(source/(stem+".json")) == sha, "预检记录与审批不符")
    files = sorted(allowed())
    for n in files:
        path = source/n
        require(path.resolve(strict=True) == path and not path.is_symlink()
                and path.stat().st_uid == os.getuid() and path.is_file(), "路径不符")
        text = path.read_text()
        require(not any(s in text for s in ("/home/", "/mnt/", '"private"', '"state_dict"',
                                             '"row_l1"', '"bias"', '"access_token"', '"password"')),
                "含非公开字段")
    report = stats.compute(source, c)
    print("primary verified", flush=True)
    check = independent(source, report)
    info = aggregate(report, diagnostics)
    print("second pass verified", flush=True)
    dest = work/("publish-"+revision()[:12])
    dest.mkdir(mode=0o700, exist_ok=False)
    for n in files:
        target = dest/"records"/n
        target.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        shutil.copyfile(source/n, target)
        require(lf(target) == (seal["files"][n] if n != "seal.json" else report["seal"]),
                "复制后指纹变化")
    reg = read(source/"registration.json")
    frozen = read(source/"frozen.json")
    receipt = dict(commit=c, plan_commit=LOCK, analysis_commit=revision(), exit=0, seal=report["seal"],
                   previous_seal=SEAL, frozen=report["frozen"], registration=lf(source/"registration.json"),
                   diagnostics=lf(source/"diagnostics.json"), opened=lf(source/"control/opened.json"),
                   train_start=timestamp(reg["start_ns"]), frozen_at=timestamp(frozen["frozen_ns"]),
                   sealed_at=timestamp(seal["done_ns"]), diagnosed_at=timestamp(diagnostics["done_ns"]),
                   train_freeze_s=(frozen["frozen_ns"]-reg["start_ns"])/1e9, verification=check)
    shutil.copyfile(source/"diagnostics.json", dest/"diagnostics.json")
    for name, result in (("summary", report), ("details", info), ("receipt", receipt)):
        write_record(dest/(name+".json"), result)
    rows = ["records/"+n for n in files] + ["summary.json", "details.json", "diagnostics.json", "receipt.json"]
    archive = work/(dest.name+".tar.gz")
    with tarfile.open(archive, "x:gz") as tar:
        for n in rows:
            f = dest/n
            item = tarfile.TarInfo(n)
            item.size = f.stat().st_size
            item.mode = 0o600
            with f.open("rb") as fd:
                tar.addfile(item, fd)
    print("archive", archive.name, file_hash(archive), len(rows), "files", archive.stat().st_size)


def check():
    report = stats.archived()
    require(report == read(REPORT/"summary.json"), "主复算与归档不同")
    d = read(REPORT/"diagnostics.json")
    receipt = read(REPORT/"receipt.json")
    require(receipt["diagnostics"] == lf(REPORT/"diagnostics.json")
            and receipt["registration"] == lf(REPORT/"records/registration.json")
            and receipt["previous_seal"] == report["previous_seal"]
            and aggregate(report, d) == read(REPORT/"details.json"), "诊断与归档不符")
    require(independent(REPORT/"records", report) == receipt["verification"], "独立复核失败")
    print("04m verified", report["seal"])


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["collect", "check"])
    action = parser.parse_args().action
    require(not os.environ.get("CUDA_VISIBLE_DEVICES"), "只在服务器隐藏 GPU 后复核")
    (check if action == "check" else collect)()
