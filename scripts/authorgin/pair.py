"""在所有无标签预测固定后，逐折一次配对 Y。计分只返回匿名计数。"""
import os
import sys

from countgin.base import FOLDS, digest, load_json, need, record, stamp
from countgin.isolation import metadata, release
from countgin.runtime import compare
from countgin.schedule import schedule
from . import access, blind, statistics_b
from .gate import DATA, environment
from .recipes import ALL, CLASSIC, REPEATS, SCREEN


def order():
    return {f"{k}-{f}": (k, f, "score", None) for k in DATA for f in FOLDS}


def records(auth, full=False):
    result = blind.fitted(auth, False)
    base = access.home()
    predicted = load_json(base/"reports/predicted.json", auth["predicted"])
    need(predicted["commit"] == auth["predictor"] and predicted["fitted"] == auth["fitted"]
         and predicted["trainer"] == auth["trainer"] and predicted["lock"] == auth["lock"]
         and predicted["environment"] == result["environment"], "预测与拟合不符")
    if full:
        prior = access.previous("predict", auth["predictor"])
        need(all(prior[k] == auth[k] for k in ("trainer", "fitted", "lock", "partition")),
             "预测准入")
        start = load_json(base/"blind/started.json", predicted["first"])
        need(all(predicted[k] == v for k, v in start.items()), "预测起点变化")
        rec = blind.collect(base/"blind", auth["predictor"], auth["fitted"], result)
        need(all(predicted[k] == v for k, v in rec.items()), "已封存预测不符")
        need(access.secure("Y") == predicted["labels"] and
             access.closed_again("H", predicted["h"]) == predicted["sealed"], "封存变化")
    return result, predicted


def verify(counts, n, c, groups):
    need(set(counts) == set(ALL), "缺方法")
    reference = None
    for m, rows in counts.items():
        seeds = [SCREEN] if m in CLASSIC else list(REPEATS)
        need([r["seed"] for r in rows] == seeds, "重复计分或顺序变化")
        for item in rows:
            a, sizes = item["confusion"], item["by_size"]
            need(len(a) == c and all(len(row) == c and sum(row) > 0 and
                 all(type(x) is int and x >= 0 for x in row) for row in a), "混淆矩阵")
            need(all(0 < d <= l <= n and l % d == 0 and 0 <= b <= l for d, l, b in sizes)
                 and [r[0] for r in sizes] == sorted(set(r[0] for r in sizes)), "组大小")
            need(sum(map(sum, a)) == n == sum(l for _, l, _ in sizes)
                 and sum(l//d for d, l, _ in sizes) == groups
                 and sum(a[i][i] for i in range(c)) == sum(b for _, _, b in sizes), "样本守恒")
            shape = [sum(row) for row in a], [r[:2] for r in sizes]
            if reference is None:
                reference = shape
            need(reference == shape, "不同模型评分样本不一致")


def worker(location, unit):
    version, auth = access.frozen("score")
    base = access.home()
    folder = base/"score"
    need(os.environ["CUDA_VISIBLE_DEVICES"] == "" and str(folder) == location and
         unit in order(), "计分目录或进程")
    k, f, _, _ = order()[unit]
    start = load_json(folder/"started.json")
    need(start["commit"] == version and start["predicted"] == auth["predicted"], "计分启动")
    compare(start["environment"], environment())
    result, manifest = records(auth)
    fold = result["datasets"][k][f]
    data = blind.predictions(base/"blind", k, f, manifest["packets"], fold)
    split = access.partition()["datasets"][k]["split"]
    need(fold["n"] == split["fold_n"][f], "折大小变化")
    record(folder/(unit+".claim"), dict(started=stamp(), worker=unit))
    packs, files, opened = access.inputs("score", k, f)
    y = packs["Y"]
    counts = statistics_b.grouped(y["y"], y["group"], data, DATA[k][2])
    need(opened == set(files), "越折")
    verify(counts, fold["n"], DATA[k][2], split["fold_groups"][f])
    path = folder/(unit+".json")
    sha = record(path, dict(commit=version, unit=unit, predicted=auth["predicted"],
                            files=files, opened=sorted(opened), counts=counts, closed=stamp()))
    path.chmod(0o400)
    print("sealed", unit, sha, flush=True)


def collect(folder, version, auth, result):
    items = {k: [] for k in DATA}
    hashes, evaluated = {}, {}
    logs = {p.stem for p in folder.glob("*.json")}
    need(logs == set(order()) | {"started"}, "计分文件不全")
    for u, (k, f, _, _) in order().items():
        info, hashes[u] = access.frozen_log(folder, u)
        data = access.partition()["datasets"][k]
        ref = {f"{k}/Y{f}.npz": data["files"][f"Y{f}.npz"]}
        need(info["commit"] == version and info["unit"] == u and
             info["predicted"] == auth["predicted"] and info["files"] == ref
             and info["opened"] == sorted(ref) and f == len(items[k]), "计分链条")
        verify(info["counts"], data["split"]["fold_n"][f], DATA[k][2],
               data["split"]["fold_groups"][f])
        items[k].append(info["counts"])
    for k in DATA:
        evaluated[k] = statistics_b.evaluate(items[k], result["datasets"][k],
                                              result["diagnostics"][k])
    return dict(receipts=hashes, counts=items, evaluated=evaluated)


def main():
    version, auth = access.frozen("score")
    env = access.parent_env()
    results, predicted = records(auth, True)
    need(env == predicted["environment"], "计分环境变化")
    base = access.home()
    folder = base/"score"
    folder.mkdir(mode=0o700)
    info = dict(commit=version, lock=auth["lock"], partition=auth["partition"], started=stamp(),
                environment=env, predicted=auth["predicted"], fitted=auth["fitted"],
                trainer=auth["trainer"], predictor=auth["predictor"])
    first = record(folder/"started.json", info)
    y = predicted["labels"]
    paths = [base/"organize"/p for p in y]
    release(paths, True)
    try:
        schedule("score", folder, "authorgin.pair", folder, order())
    finally:
        release(paths, False)
    sealed = access.closed_again("Y", y)
    need(access.closed_again("H", predicted["h"]) == predicted["sealed"] and
         digest(folder/"started.json") == first, "H 被打开或登记变化")
    meta = collect(folder, version, auth, results)
    blind.collect(base/"blind", auth["predictor"], auth["fitted"], results)
    need(all(metadata(p)[-1] == 0 for p in paths), "Y 未封")
    report = dict(**info, closed=stamp(), first=first, sealed=sealed,
                  diagnostics=results["diagnostics"], **meta)
    print(record(base/"reports/scored.json", report))


if __name__ == "__main__":
    if len(sys.argv) == 1:
        main()
    else:
        worker(*sys.argv[1:])
