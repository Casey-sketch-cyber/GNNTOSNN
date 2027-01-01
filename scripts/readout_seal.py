"""联结训练、探针、一次前向、派生评分四段凭据。复核不用读取 W。"""
from direct_export import read
from gin_dose_audit import directory, hex64
from gin_noise import require
from gin_noise_sources import lf
from gin_study import content_hash
import readout_audit as models
from readout_held import N, start_record, verify_result
from readout_held_trial import validate as validate_trial
from readout_model import LOCK, PLANS
from readout_probe import TRAIN
import readout_probe_audit as probes


def joint(fit, probe, commit, at, trial, *, parameters=False):
    validate_trial(trial, commit)
    trained = models.verified(fit, TRAIN)
    probe_commit = read(probe/"registration.json")["commit"]
    frozen = probes.verified(fit, probe, probe_commit, models=parameters)
    jobs, reg = models.registration(fit, TRAIN, "confirm")
    require(at > frozen["frozen_ns"] > trained["frozen_ns"] and frozen["frozen"] == content_hash(trained)
            and len(jobs) == trained["count"]
            and reg["data"]["splits"]["W"]["count"] == N and len({j.key for j in jobs}) == len(jobs),
            "权重与特征冻结次序或数量错误")
    require(all(frozen["frozen_ns"] < r["cases"][0]["start_ns"]
                and r["cases"][-1]["done_ns"] < at for r in trial), "合成预演时段不符")
    return dict(train=TRAIN, probe=probe_commit, commit=commit, plans=PLANS, lock=LOCK, trial=trial,
                models=content_hash(trained), features=content_hash(frozen), seed_stream=47031,
                holdout=reg["data"]["splits"]["W"]["file"], jobs=[j.key for j in jobs],
                count=len(jobs), joint_ns=at)


def verify_joint(fit, probe, folder, commit, *, parameters=False):
    receipt = read(folder/"joint.json")
    require(receipt == joint(fit, probe, commit, receipt["joint_ns"], receipt["trial"],
                             parameters=parameters),
            "联合冻结记录不符")
    return receipt


def capture_manifest(fit, probe, folder, commit):
    record = verify_joint(fit, probe, folder, commit)
    opened = read(fit/"release.json")
    require(opened["start_ns"] > record["joint_ns"] and
            opened == dict(commit=commit, joint=content_hash(record), start_ns=opened["start_ns"]),
            "联合冻结与解封不符")
    jobs, _ = models.registration(fit, TRAIN, "confirm")
    last, labels = [opened["start_ns"]]*2, set()
    names = ["joint.json"]+directory(folder, "opened", jobs)+directory(folder, "captured", jobs)
    names += directory(folder, "pressure", jobs)
    for job in jobs:
        start = read(folder/"opened"/(job.key+".json"))
        row = read(fit/"training"/(job.key+".json"))
        obj = read(folder/"captured"/(job.key+".json"))
        card = (job.seed-1) % 2
        event = read(folder/"pressure"/(job.key+".json"))
        checks = event["checks"]
        require(event == dict(card=card, key=job.key, checks=checks, reason=None)
                and 1 <= len(checks) <= 2 and last[card] < checks[0]["ns"] <= checks[-1]["ns"]
                < start["start_ns"] and all(p["ratio"] is None and p["free"] >= 12*1024 for p in checks)
                and (checks[-1]["sm"] == checks[-1]["loads"] == 0 or
                     (checks[-1]["sm"] <= 25 and checks[-1]["loads"] <= 8192
                      and checks[-1]["free"] >= 16384)), "前向压力回执不符")
        require(start == start_record(row, job, opened, start["start_ns"])
                and obj == dict(**start, rows=N, raw=obj["raw"], labels=obj["labels"],
                                done_ns=obj["done_ns"]) and hex64(obj["raw"]) and hex64(obj["labels"])
                and last[card] < start["start_ns"] < obj["done_ns"], "留出前向回执或次序错误")
        last[card] = obj["done_ns"]
        labels.add(obj["labels"])
    require(len(labels) == 1, "确认模型使用的图序不一致")
    return dict(commit=commit, joint=content_hash(record), labels=labels.pop(), count=len(jobs),
                release=lf(fit/"release.json"), done_ns=max(last),
                files={n: lf(folder/n) for n in names})


def verify_capture(fit, probe, folder, commit):
    raw = read(folder/"capture.json")
    require(raw == capture_manifest(fit, probe, folder, commit), "前向封存记录不符")
    return raw


def finish(fit, probe, folder, commit):
    raw = verify_capture(fit, probe, folder, commit)
    jobs, reg = models.registration(fit, TRAIN, "confirm")
    edges = reg["data"]["splits"]["W"]["edges"]
    files = dict(raw["files"])
    for n in ["capture.json"]+directory(folder, "scoring", jobs)+directory(folder, "scores", jobs):
        files[n] = lf(folder/n)
    last = raw["done_ns"]
    for job in jobs:
        start = read(folder/"scoring"/(job.key+".json"))
        item = read(folder/"scores"/(job.key+".json"))
        row = read(folder/"captured"/(job.key+".json"))
        require(start == dict(key=job.key, captured=content_hash(row), seal=content_hash(raw),
                              ns=start["ns"]) and item == dict(**start, result=item["result"],
                              done_ns=item["done_ns"]) and last < start["ns"] < item["done_ns"],
                "计分次序或凭据不符")
        verify_result(job, item["result"], edges)
        last = item["done_ns"]
    return dict(commit=commit, train=TRAIN, files=files, release=raw["release"],
                joint=raw["joint"], count=len(jobs), done_ns=last)


def verified(fit, probe, folder, commit):
    obj = read(folder/"seal.json")
    require(obj == finish(fit, probe, folder, commit), "最终封存与记录不同")
    return obj
