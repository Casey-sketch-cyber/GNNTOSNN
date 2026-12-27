"""05a 从封存记录导出可审查的汇总。绝不打开留出输入、标签或任何逐例概率。"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics

ORDER = "gin gcn sage gatv2 pna ginmean sets gru transformer full time logit constant".split()


def read(file):
    return json.loads(file.read_bytes())


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(file):
    with file.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def save(file, data):
    with file.open("x", encoding="utf8", newline="\n") as fp:
        json.dump(data, fp, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        fp.write("\n")


def records(root):
    registration = read(root/"registered.json")
    chosen = read(root/"chosen.json")
    frozen = read(root/"frozen.json")
    check(registration["commit"] == chosen["commit"] == frozen["commit"]
          and frozen["choice"] == sha(root/"chosen.json")
          and frozen["registration"] == chosen["registration"] == sha(root/"registered.json")
          and len(chosen["entries"]) == 313 and len(frozen["files"]) == 401
          and len(frozen["entries"]) == 90, "冻结登记不完整")
    rows, detail = [], {}
    for key, digest in sorted(frozen["files"].items()):
        folder = root/"models"/key
        check(sha(folder/"record.json") == digest, "训练记录变化")
        r = read(folder/"record.json")
        check(r["key"] == key and r["reload_exact"] and r["model"] in ORDER
              and all(math.isfinite(row["val_auc"]) for row in r["epochs"]), "重载或轮次错误")
        check(r["commit"] == registration["commit"] and r["stage"] in ("screen", "confirm"),
              "训练提交不符")
        check((key in chosen["entries"]) == (r["stage"] == "screen"), "筛选清单不符")
        if key in chosen["entries"]:
            check(chosen["entries"][key] == digest, "选型依据变化")
        if key in frozen["entries"]:
            check(frozen["entries"][key] == digest, "冻结目标变化")
        row = {name: r[name] for name in ("key", "seed", "stage", "model", "lane", "candidate", "config",
            "parameters", "chosen", "val_auc", "threshold", "reload_exact", "weights", "val_prediction")}
        for name in ("leaves", "initial", "iterations", "objective", "gradient"):
            if name in r:
                row[name] = r[name]
        row.update(total_rounds=len(r["epochs"]), selected=key in frozen["entries"], file=digest,
                   fit_seconds=(r["trained_ns"]-r["start_ns"])*1.e-9,
                   with_reload_seconds=(r["end_ns"]-r["start_ns"])*1.e-9)
        rows.append(row)
        detail[key] = r
    return registration, chosen, frozen, rows, detail


def whole(primary, registration, chosen, frozen, rows):
    table = {}
    for name in ORDER:
        tag = chosen["models"][name]
        all_fits = [r for r in rows if r["model"] == name]
        early = [r for r in all_fits if r["stage"] == "screen"]
        final = [r for r in all_fits if r["selected"]]
        check(sorted(r["seed"] for r in final) == ([0] if name in ("constant", "logit")
              else list(range(5111, 5119))), "确认种子错误")
        check(all(r["candidate"] == tag["index"] and r["config"] == tag["config"] for r in final), "选型不符")
        check(len({r["parameters"] for r in final}) == 1, "参数量不符")
        choices = [statistics.mean(r["val_auc"] for r in early if r["candidate"] == j)
                   for j in range(len(tag["mean_auc"]))]
        check(choices == tag["mean_auc"] and choices.index(max(choices)) == tag["index"], "候选表错误")
        table[name] = dict(selection=tag, n_screen=len(early), n_final=len(final),
                           parameters=final[0]["parameters"], mean_fit_seconds=statistics.mean(
                           r["fit_seconds"] for r in final), epochs=[r["chosen"] for r in final],
                           seconds_over_grid=math.fsum(r["fit_seconds"] for r in all_fits),
                           val_mean_auc=statistics.mean(r["val_auc"] for r in final),
                           thresholds=[r["threshold"] for r in final])
    return dict(commit=registration["commit"], primary=primary, versions=registration["versions"],
                approval=registration["approval"], source=registration["source"], grid=registration["grid"],
                t_stats=registration["stats"], data_commit=registration["data_commit"],
                fits=len(rows), predicted_models=len(frozen["entries"]), panel=table)


def analyze(root, dest, seal):
    results = read(root/"results.json")
    check(results["seal"] == seal == sha(root/"sealed.json") and results["weekly"] == sha(root/"weekly.json")
          and results["opened"] == sha(root/"label-opened.json") and not (root/"halt").exists(),
          "结果或封存来源不一致")
    reg, chosen, frozen, rows, detail = records(root)
    primary = reg["primary"]
    check(results["commit"] == reg["commit"] and results["registration"] == sha(root/"registered.json")
          and results["primary"] == primary, "结果提交不符")
    table = whole(primary, reg, chosen, frozen, rows)
    sealed = read(root/"sealed.json")
    check(set(sealed["entries"]) == set(frozen["entries"]), "预测名单与冻结名单不符")
    predictions = []
    for key, digest in sorted(sealed["entries"].items()):
        f = root/"outputs"/key/"record.json"
        r = read(f)
        check(r["key"] == key and sha(f) == digest and r["fitted"] == frozen["entries"][key]
              and r["threshold"] == detail[key]["threshold"] and r["weights"] == detail[key]["weights"]
              and r["n"] == results["n"], "预测对应关系错误")
        predictions.append(dict(key=key, weights=r["weights"], threshold=r["threshold"],
                                probabilities=r["probabilities"], record=digest,
                                seconds=(r["end_ns"]-r["start_ns"])*1.e-9, n=r["n"]))
    names = ["registered", "screen-start", "screen-done", "chosen", "confirm-start", "confirm-done",
             "frozen", "input-opened", "released", "infer-start", "infer-done", "sealed", "label-opened", "results"]
    timeline = []
    for name in names:
        file = root/(name+".json")
        record = read(file)
        field = {"input-opened": "start", "results": "completed"}.get(name, "time_ns")
        tick = record[field]
        check(not timeline or tick > timeline[-1]["ns"], "时间次序不符")
        timeline.append(dict(step=name, ns=tick, sha256=sha(file)))
    check(all(r["reload_exact"] for r in rows) and len(predictions) == 90, "汇总缺少记录")
    dest.mkdir(mode=0o700)
    save(dest/"training.json", table)
    save(dest/"receipts.json", dict(commit=reg["commit"], timeline=timeline, predictions=predictions))
    with (dest/"trials.jsonl").open("x", encoding="utf8") as fp:
        for row in rows:
            fp.write(json.dumps(row, sort_keys=True, allow_nan=False)+"\n")
    for name in ("weekly.json", "results.json"):
        with (dest/name).open("xb") as out:
            out.write((root/name).read_bytes())
        check(sha(dest/name) == sha(root/name), "统计传输信息出错")
    digest = {file.name: dict(size=file.stat().st_size, sha=sha(file)) for file in sorted(dest.iterdir())}
    print(json.dumps(digest, sort_keys=True))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seal", required=True)
    opt = ap.parse_args()
    analyze(opt.root, opt.out, opt.seal)
