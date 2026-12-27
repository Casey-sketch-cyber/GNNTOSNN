"""唯一一次把已封存的预测与外折真值配对。对外只给按折/编号汇总的计数。"""
import hashlib
import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from .base import (DATA, FOLDS, HERE, ROOT, digest, guarded, load_json, need, read_pack,
                   record, stamp)
from .isolation import (CLOSED, MANIFEST, get_manifest, metadata, seal_state, sources,
                        transition)
from .metrics import grouped, replay
from .predict import check_outputs, plans_for, sealed_fit, validate
from .runtime import versions
from .schedule import assignment
from .spec import ALL, NETS


def monitor(s):
    """父进程遇到任何研究分折文件的重复或未授权打开，立即拒绝。"""
    root = (s/"organize").resolve()
    opened = []
    expected = [f"{k}/Y{i}.npz" for k in DATA for i in FOLDS]

    def hook(event, args):
        if event != "open" or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        name = os.fsdecode(args[0])
        if not name.endswith(".npz"):
            return
        path = Path(name).resolve()
        if not path.is_relative_to(root):
            return
        ref = path.relative_to(root).as_posix()
        need(len(opened) < len(expected) and ref == expected[len(opened)]
             and args[1] in ("r", "rb"), "越界或重复读取真值")
        opened.append(ref)

    sys.addaudithook(hook)
    return opened, expected


def check_sealed(s, app, plans):
    """只读预测及其回执，检查 H 已重新关闭、Y 尚未开启。"""
    base = s/"private/predict01"
    started = load_json(base/"start.json")
    predicted = load_json(s/"reports/predicted.json", app["predicted"])
    sealed = load_json(base/"sealed.json", app["sealed"])
    need(started["version"] == predicted["version"] == sealed["version"] == app["predict"]
         and predicted["frozen_models"] == app["freeze"] == started["freeze"]
         and sealed["start"] == predicted["start"] == digest(base/"start.json")
         and predicted["sealed"] == app["sealed"] and predicted["H_closed"]
         and predicted["Y_unopened"], "预测未正确封存")
    need(started["environment"] == versions(get_manifest(s)["packages"], full=True), "环境改变")
    need(started["kernel"] == digest(s/"private/fit01/kernel05b.so"), "核实现不符")
    keys = {f"organize/{key}/H{f}.npz" for key in DATA for f in FOLDS}
    need(set(sealed["H_closed"]) == keys and all(
        metadata(s/path) == state and state[-1] == 0 for path, state in sealed["H_closed"].items()),
        "封存后 H 的权限或时间戳发生变化")
    info, totals = check_outputs(s, base, app["predict"], plans)
    need(info == sealed["receipts"] == predicted["receipts"] and totals == predicted["totals"],
         "预测清单被改动")
    seal_state(s, "Y")
    need(predicted["finished"] > started["opened"] and all(
        load_json(base/unit/"receipt.json", rec["receipt"])["finish"] <= predicted["finished"]
        for unit, rec in info.items()), "预测时间不符")
    return info


def treatment(s, complete):
    """训练元数据来自站内记录。先核对冻结时的逐文件指纹，各候选只汇总最佳轮。"""
    data = {}
    for key in DATA:
        rows = []
        for i in FOLDS:
            pack = complete["models"][f"{key}-{i}"]
            for name in ALL:
                item = pack[name]
                unit = item["unit"]
                path = s/"private/fit01"/unit
                source = load_json(path/"receipt.json", complete["tasks"][unit])
                final = {t["file"] for t in item["selected"]}
                for model, checksum in item["trials"].items():
                    t = load_json(path/(Path(model).stem+".json"), checksum)
                    n, loss = t["val"][t["chosen"]-1]
                    row = {k: t[k] for k in ("seed", "method", "config", "hash", "chosen",
                                             "train_correct", "train_loss", "reload", "seconds",
                                             "order", "weights", "initial", "parameters",
                                             "degree_log", "terminal", "inputs") if k in t}
                    row.update({"fold": i, "v_correct": n, "v_loss": loss, "stopped": len(t["val"]),
                                "nt": source["train"], "nv": source["valid"],
                                "majority": source["majority"], "final": model in final,
                                "trial": checksum})
                    if name in NETS:
                        row["old"] = replay(t["val"])
                        row["old_v"] = t["val"][row["old"][0]-1]
                    rows.append(row)
        need(len(rows) == 1290 and sum(r["final"] for r in rows) == 510, "统计清单")
        data[key] = rows
    return data


def load_all_predictions(s, receipts, manifest):
    predicted = {}
    for unit, (key, fold, family, _) in assignment("predict").items():
        out = read_pack(s/"private/predict01"/unit/"output.npz", receipts[unit]["output"])
        n = sum(manifest["datasets"][key]["split"]["fold_classes"][fold])
        validate(out, family, key, n)
        target = predicted.setdefault((key, fold), {})
        need(not set(target).intersection(out), "重复预测")
        target.update(out)
    need(len(predicted) == len(DATA)*len(FOLDS) and all(set(x) == set(ALL) for x in predicted.values()),
         "缺少预测")
    return predicted


def reveal_single(path, expected, before):
    """对一个尚未打开的 Y 文件只读一次，关闭后在内存里校验并解码。"""
    need(metadata(path) == before and before[3] == 0, "Y 不在原始封存状态")
    try:
        path.chmod(0o400)
        raw = path.read_bytes()
    finally:
        path.chmod(0)
    need(metadata(path)[3] == 0 and hashlib.sha256(raw).hexdigest() == expected, "Y 文件指纹")
    with np.load(io.BytesIO(raw), allow_pickle=False) as data:
        need(set(data.files) == {"y", "g"}, "计分字段错误")
        return data["y"], data["g"]


def pair_once(s, manifest, predictions, sealed, path):
    """外折一次，所有方法共享同一次标签读取。写入成功前禁止再进入。"""
    path.mkdir(mode=0o700)
    record(path/"started.json", {"start": stamp(), "folds": len(predictions)})
    counts, fragments = {}, {}
    for key, (_, _, k, _, _) in DATA.items():
        info = manifest["datasets"][key]["split"]
        folds, seen = [], set()
        for fold in FOLDS:
            allowed = sources(s, key, fold, "score")
            (name, expected), = allowed.items()
            y, g = reveal_single(s/"organize"/name, expected, sealed[name])
            need(y.ndim == g.ndim == 1 and y.shape == g.shape and y.dtype == g.dtype == np.int32
                 and np.bincount(y, minlength=k).tolist() == info["fold_classes"][fold],
                 "目标计数与准备阶段不同")
            ids = set(g.tolist())
            need(not seen.intersection(ids) and len(ids) == info["fold_groups"][fold], "签名跨折")
            seen.update(ids)
            summary = grouped(y, g, predictions[(key, fold)], k)
            piece = f"{key}-{fold}.json"
            fragments[piece] = record(path/piece, summary)
            folds.append(summary)
        need(len(seen) == info["groups"], "组数不同")
        counts[key] = folds
    for key in DATA:
        for fold in FOLDS:
            piece = f"{key}-{fold}.json"
            need(load_json(path/piece, fragments[piece]) == counts[key][fold], "折级计数不符")
    record(path/"paired.json", fragments)
    return counts


def check_version(before, version):
    subprocess.run(["git", "merge-base", "--is-ancestor", before, version],
                   cwd=ROOT, check=True)
    subprocess.run(["git", "diff", "--quiet", before, version, "--",
                    "scripts/countgin", ":(exclude)scripts/countgin/score.py",
                    ":(exclude)scripts/countgin/metrics.py", ":(exclude)scripts/countgin/report.py",
                    ":(exclude)scripts/countgin/recheck.py"], check=True, cwd=ROOT)


def main(s):
    version, app = guarded("score", "05b-score-approved.json", [HERE/"score.py", HERE/"metrics.py"])
    need(app["manifest"] == MANIFEST and app["closed"] == CLOSED
         and os.environ.get("CUDA_VISIBLE_DEVICES") == "", "封存来源或设备")
    check_version(app["predict"], version)
    dest, path = s/"reports", s/"private/score01"
    need(not path.exists() and dest.is_dir() and
         all(not (dest/n).exists() for n in ("counts.json", "trials.json", "scored.json")),
         "已有计分尝试或位置错误")
    opened, expected = monitor(s)
    manifest = get_manifest(s)
    complete = sealed_fit(s, app)
    plans = plans_for(complete, assignment("predict"))
    receipts = check_sealed(s, app, plans)
    predictions = load_all_predictions(s, receipts, manifest)
    trials = treatment(s, complete)
    before = seal_state(s, "Y")
    need(set(transition(s, "Y")) == {s/"organize"/p for p in before}, "Y 集合不同")
    need(not opened, "提前开启了分折包")
    counts = pair_once(s, manifest, predictions, before, path)
    need(opened == expected, "真实读取集合与顺序不匹配")
    counts_sha = record(dest/"counts.json", counts)
    trials_sha = record(dest/"trials.json", trials)
    need(all(metadata(s/"organize"/p)[3] == 0 for p in before), "未恢复 Y 权限")
    print(record(dest/"scored.json",
                 {"version": version, "started": load_json(path/"started.json")["start"],
                  "finish": stamp(), "predicted": app["predicted"], "freeze": app["freeze"],
                  "sealed": app["sealed"], "counts": counts_sha, "trials": trials_sha,
                  "closed": True, "folds": len(predictions), "labels_opened_once": True,
                  "opened": opened, "manifest": app["manifest"],
                  "fragments": load_json(path/"paired.json")}))


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
