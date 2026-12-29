"""只在 B 配置、代码和计分规则冻结之后，解封 A 的逐轮匿名正确数一次。"""
from decimal import Decimal, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from math import sqrt
import os

from authorgin import curves, gate
from countgin.base import (FOLDS, ROOT, check, load_json, need,
                           record, stamp)
from countgin.isolation import metadata, release

PROGRAM = "92904d3493e3eef94df651bd93dcb171aa62b5d7"
PREP = "149f53085dddaf147df120746e1e73c018995d88"
INTAKE = "baefb0eee1c5b28a6b8f485df207ca65a39e4b5c47e4402bef6beda8b310e075"
# 论文表 1 印刷的一位小数，单位为 0.1 个百分点。
TARGET = {"rb": (924, 25), "r5": (575, 15)}


def rounded_tenth(w, sd=False):
    with localcontext() as ctx:
        ctx.prec = 50
        d = Decimal(w.numerator)/Decimal(w.denominator)
        y = d.sqrt() if sd else d
        return int((10*y).to_integral_value(rounding=ROUND_HALF_EVEN))


def cell_score(matrix, sizes, cell, target):
    need(len(matrix) == len(sizes) == 10 and all(type(n) is int and n > 0 for n in sizes)
         and all(len(row) == 350 and all(type(k) is int and 0 <= k <= n for k in row)
                 for row, n in zip(matrix, sizes, strict=True)), "曲线形状或分母")
    by_epoch = [sum(Fraction(10*k, n) for k, n in zip(col, sizes, strict=True))
                for col in zip(*matrix, strict=True)]
    top = max(by_epoch)
    index = by_epoch.index(top)
    hits = [row[index] for row in matrix]
    fold = [Fraction(100*k, n) for k, n in zip(hits, sizes, strict=True)]
    variance_sum = sum((x-top)**2 for x in fold)
    pop, sample = variance_sum/10, variance_sum/9
    delta = top-Fraction(target[0], 10)
    r = [rounded_tenth(top), rounded_tenth(pop, True), rounded_tenth(sample, True)]
    batch, dropout = gate.GRID[cell]
    return top, dict(cell=cell, batch=batch, dropout=dropout, epoch=index+1,
                     tied_epochs=by_epoch.count(top), n=sizes, hits=hits,
                     mean=float(top), folds=list(map(float, fold)),
                     sd_population=sqrt(pop), sd_sample=sqrt(sample),
                     mean_delta=float(delta), close=abs(delta) <= 1,
                     rounded_tenths=r, mean_matches=r[0] == target[0],
                     sd_population_matches=r[1] == target[1],
                     sd_sample_matches=r[2] == target[1],
                     population_matches=r[:2] == list(target),
                     sample_matches=r[::2] == list(target))


def summarize(data):
    need(set(data) == set(gate.DATA), "库不全")
    results = {}
    for key, item in data.items():
        grid = item["fold_hits_by_cell"]
        need(len(grid) == len(gate.GRID) == 4 and sum(item["fold_sizes"]) == gate.DATA[key][1],
             "格数或图数")
        rows = [cell_score(matrix, item["fold_sizes"], i, TARGET[key])
                for i, matrix in enumerate(grid)]
        best = max(v for v, _ in rows)
        winners = [i for i, (v, _) in enumerate(rows) if v == best]
        results[key] = dict(paper_tenths=list(TARGET[key]), selected=winners[0],
                            ties=winners, cells=[r for _, r in rows])
    return results


def verify_lock(config):
    # 审查后的拟合入口是独立提交，不读取 B 的任何运行目录或结果。
    execution = config["trainer"]
    gate.git("merge-base", "--is-ancestor", execution, "HEAD")
    parent = gate.git("rev-parse", execution+"^")
    name = "tasks/05c-fit-approved.json"
    doc = load_json(ROOT/name)
    need(gate.git("diff", "--name-only", parent, execution) == name and doc["version"] == parent
         and doc["stage"] == "fit" and doc["lock"] == config["lock"] and
         doc["approved"] == config["approved"] and doc["protocol"] == gate.PROTOCOL,
         "B 未冻结")
    gate.git("merge-base", "--is-ancestor", config["lock"], parent)
    need(not gate.git("diff", "--name-only", execution, "HEAD", "--", name),
         "批准后修改")
    need(not gate.git("diff", "--name-only", config["lock"], "HEAD", "--",
                      "scripts/authorgin", "scripts/author_exercise.py",
                      "tasks/05c-race.md", "tasks/05c-fit.md", "tasks/05c-score.md",
                      "tasks/05c-fit-checks.md", "tasks/05c-integration.md"), "B 代码有变化")
    need(not gate.git("diff", "--name-only", PROGRAM, "HEAD", "--",
                      *("scripts/authorgin/"+f+".py" for f in
                        ("curves", "exact", "legacy", "intake", "gate"))), "A 代码有变化")


def main():
    version, auth = gate.admit("summary")
    base = gate.root()
    need(os.environ["CUDA_VISIBLE_DEVICES"] == "" and base.parent.name != "rank", "A 位置")
    verify_lock(auth)
    reports = base/"reports"
    checked = auth["checked"]
    gate.git("merge-base", "--is-ancestor", checked, version)
    proof = load_json(reports/("summary-test-"+checked[:10]+".json"), auth["test"])
    need(proof["commit"] == checked and proof["synthetic"] is True and proof["negative"]
         and proof["environment"] == gate.environment()
         and not gate.git("diff", "--name-only", checked, version, "--",
                          "scripts/author_summary.py", "scripts/author_check_summary.py",
                          "scripts/author_verify_a.py"), "A 的选择规则未经合成核验")
    arch = base/"source/upstream/dataset.zip"
    source = load_json(reports/"intake.json", INTAKE)
    a = load_json(reports/"curves.json", auth["curves"])
    need(source["commit"] == PREP and a["commit"] == PROGRAM and
         a["environment"] == source["environment"] == gate.environment(True), "训练来源")
    run = base/"curves"
    header = load_json(run/"started.json", a["started_sha"])
    need(all(a[k] == v for k, v in header.items()) and
         a["receipts"] == curves.receipts(run, PROGRAM, source), "训练回执")
    sealed = [arch]+[base/"author"/(k+".npz") for k in gate.DATA]
    closed = {p: metadata(p) for p in sealed}
    need(all(s[-1] == 0 for s in closed.values()), "原归档和输入应封存")
    paths = [run/"private"/(s+".json") for s in a["receipts"]]
    need(len(paths) == 80, "训练份数")
    work = base/"replication"
    work.mkdir(mode=0o700)
    claim = dict(commit=version, curves=auth["curves"], lock=auth["lock"],
                 trainer=auth["trainer"], opened=stamp())
    start = record(work/"once.json", claim)
    rows = {}
    release(paths, True)
    try:
        for path in paths:
            rec = dict(a["receipts"][path.stem])
            doc = load_json(path, rec.pop("curve"))
            series = doc.pop("correct")
            need(doc == rec, "摘要不符")
            rows[rec["id"]] = series
    finally:
        release(paths, False)
    data = {}
    for k, (_, total, _) in gate.DATA.items():
        sizes = source["datasets"][k]["fold_n"]
        grids = [[rows[curves.name(k, f, cell)] for f in FOLDS] for cell in range(4)]
        need(sum(sizes) == total and len(grids) == 4, "折或配置")
        data[k] = dict(fold_sizes=sizes, fold_hits_by_cell=grids)
    need(all(metadata(p) == old for p, old in closed.items()) and
         all(metadata(p)[-1] == 0 for p in paths) and
         a["receipts"] == curves.receipts(run, PROGRAM, source), "重封")
    check(work/"once.json", start)
    counts = record(reports/"replication-counts.json", dict(program=PROGRAM, data=data))
    result = summarize(data)
    report = dict(**claim, closed=stamp(), program=PROGRAM, counts=counts, results=result,
                  intake=INTAKE, opened_curves=80, total_steps=80*350*50, exposure="validation")
    print("counts", counts)
    print(record(reports/"replication.json", report))


if __name__ == "__main__":
    main()
