"""仅对已有的 GIN 训练图记录和阶段 1 验证汇总做事后算术复核。"""
import hashlib
import json
from fractions import Fraction
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]/"results/stage1"
DATA = ("mnist-sp", "cifar10-sp")
SEEDS = (41, 95, 12, 35)
GROUPS = ("channel", "degree", "random")
ROUNDS = (
    ("attribution/debug", "59cc963d37ca834f0646618dc970dee04f859d52"), ("if-threshold/100", "e8d47d5088faa730cb9de6d1f3f7752b7bb258d6"),
    ("pool-threshold/100", "4c079bd0270f8af04057a173dca892976be78673"), ("static-bias/100", "552669d82f533f11ae8f3b6b4a83d24d2d6a0ae8"),
    ("receiver-timing/100", "94511ec74158475c2fb87e7ee05999d31d811392"), ("output-calibration/100", "46cc3bb6e91cf05104569ae3bf8954ba55aea65a"),
)
FOUR = ("CC", "DC", "RC", "CD", "CR", "DD", "RR",
        "old_CC", "pool_CC", "C_out", "D_out", "R_out")


def read(path):
    # 按归档十进制精确计算，避免舍入决定组合。
    return json.loads((ROOT/path).read_bytes(), parse_float=Fraction)


def count(score):
    value = 10*score["accuracy"]
    n = round(value)
    if not 0 <= n <= 1000 or abs(value-n) > Fraction(1, 10**7) or n != score.get("correct", n):
        raise ValueError("不能还原 1,000 张图的正确数")
    return n


def records(dataset, seed):
    batch, digests = [], []
    for i, (sub, commit) in enumerate(ROUNDS):
        path = f"{sub}/{dataset}/gin/seed{seed}.json"
        x = read(path)
        if i < 2:
            digests.append(hashlib.sha256((ROOT/path).read_bytes().replace(b"\r\n", b"\n")).hexdigest())
        if (x["validation"] is not False or x["phase"] != ("100" if i else "debug")
                or x["commit"] != commit or x["steps"] != 4 or x["count"] != 1000
                or x["seed"] != seed or x["cell"] != f"{dataset}/gin" or x["dtype"] != "torch.float32"
                or [v["c"] for v in x["rows"]] != [0, 1, 2]):
            raise ValueError(sub)
        batch.append(x)
    if (batch[1]["previous_sha256"] != digests[0]
            or any(batch[i]["node_sha256"] != digests[1] for i in (2, 4, 5))):
        raise ValueError("上轮归档摘要不符")
    for key in ("teacher_commit", "weights_sha256", "archive_sha256", "config_sha256", "indices_sha256",
                "calibration_sha256", "input_sha256"):
        items = batch[1:] if key == "input_sha256" else batch
        if any(v[key] != items[0][key] for v in items):
            raise ValueError(key)
    for rows in zip(*(x["rows"] for x in batch), strict=True):
        a, b, c, d, e, f = rows
        if (any(row["q"] != a["q"] for row in rows[:5])
                or any(row["bounds"] != a["bounds"] for row in rows[:4])
                or any(row["cal_graph_sha256"] != b["cal_graph_sha256"] for row in rows[1:])):
            raise ValueError("校准图、分位数或组界不符")
        node = b["locked"]["file_sha256"]
        if (d["files"] != dict(node=node, pool=c["locked"]["file_sha256"])
                or node != e["source"] or node != f["source"]
                or e["locked"]["theta_sha256"] != f["locked"]["base_sha256"]
                or e["locked"]["file_sha256"] != f["receiver_lock"]
                or e["arms"]["A"]["score"] != f["receiver"]):
            raise ValueError("旧表或同轮 A 引用不符")
        tables = [a["methods"]["A"], b["new"], c["new"], d["metrics"]]
        # 03e、03f 的同轮 A 只作复现检查，不重复计入选项。
        for row, keys in ((e, ("M", "J", "R")), (f, ("Sa", "Ha", "Ea", "V", "S", "H", "E"))):
            if set(row["arms"]) != {"A", *keys}:
                raise ValueError("未识别的组")
            tables.append({k: row["arms"][k]["score"] for k in keys})
        if any(set(t) != set(GROUPS) for t in tables[:3]) or set(tables[3]) != set(FOUR):
            raise ValueError("旧对照不完整")
        scores = [v for t in tables for v in t.values()]
        if len({round(10*(x["accuracy"]+x["drop"])) for x in scores}) != 1:
            raise ValueError("教师答对数不符")
        choices = [max(count(v) for v in t.values()) for t in tables]
        triplets = [[t[k]["error"] for k in GROUPS] for t in tables[:3]]
        # 最后两组还会改变偏置的分组，仅作放宽口径的敏感性检查。
        for group in (("CC", "DC", "RC"), ("C_out", "D_out", "R_out"),
                      ("CC", "DD", "RR"), ("CC", "CD", "CR")):
            triplets.append([tables[3][k]["error"] for k in group])
        yield choices, triplets


def upper(rows):
    """每一行任选一个配套三元组，求 1 - sum(D)/sum(C) 的精确最大值。"""
    if not rows or any(not row for row in rows):
        raise ValueError("缺失一行")
    rows = [[tuple(Fraction(x) for x in option) for option in row] for row in rows]
    if any(c <= 0 or min(d, r) < 0 for row in rows for c, d, r in row):
        raise ValueError("误差或分母非法")
    ratio = Fraction(1)
    # 每轮选择使 sum(D - ratio*C) 最小的组合。如果和为零，ratio 已是全局最小比值。
    # 首轮后比值只可能严格下降或停止。有限组合保证终止。
    while True:
        picks = [min(range(len(z)), key=lambda i: z[i][1]-ratio*z[i][0]) for z in rows]
        c, d, r = map(sum, zip(*(z[i] for z, i in zip(rows, picks, strict=True)), strict=True))
        if d == ratio*c:
            return dict(degree=100*(1-ratio), random=100*(1-Fraction(r, c)),
                        channel=c/len(rows), grouped=d/len(rows), indices=picks)
        ratio = Fraction(d, c)


def timing(dataset):
    """对照 03f 的同轮 A 和 V，按各自实际上游诊断。"""
    sites = [f"blocks.{i}.mlp.{j}" for i in range(4) for j in (2, 5)]
    rows = [row for seed in SEEDS for row in read(
        f"output-calibration/100/{dataset}/gin/seed{seed}.json")["rows"]]
    delays = [0]*7
    codes = []
    replays = []
    for row in rows:
        a, v = (row["locked"]["arms"][arm] for arm in ("A", "V"))
        choices = v["choice"]
        if (a["choice"] != [[0, 0]]*8 or a["theta_sha256"] != v["theta_sha256"]
                or len(choices) != 8 or choices[0] != [0, 0]
                or any(i or c not in (0, 2, -2, 4, -4) for i, c in choices)):
            raise ValueError("A 与 V 有时机以外的档位变化")
        for i, (_, code) in enumerate(choices[1:]):
            delays[i] += int(code > 0)
            codes.append(code)
        replays.append(max(count(row["receiver"]), count(row["arms"]["A"]["score"])))
    out = dict(delays=delays, max_delay=codes.count(4), advance=sum(c < 0 for c in codes))
    for arm in ("A", "V"):
        layers = [row["arms"][arm]["layers"] for row in rows]
        if any(set(x) != set(sites) for x in layers):
            raise ValueError("激活位置不齐")
        stats = [x[k] for x in layers for k in sites[1:]]
        total = {k: sum(x[k] for x in stats) for k in ("positions", "over", "under", "target_energy")}
        for side in ("over", "under"):
            name = side + "_energy"
            total["pooled_" + side] = 100*sum(x[name] for x in stats)/total["target_energy"]
            total["mean_" + side] = 100*mean(x[name]/x["target_energy"] for x in stats)
        total["correct"] = sum(count(row["arms"][arm]["score"]) for row in rows)
        out[arm] = total
    if out["A"]["positions"] != out["V"]["positions"]:
        raise ValueError("比较位置不齐")
    return out, replays


def six(dataset):
    values = [v for seed in SEEDS for v in records(dataset, seed)]
    counts, rows = zip(*values, strict=True)
    best = [sum(max(c[:k]) for c in counts) for k in range(1, 7)]
    details, replays = timing(dataset)
    extra = sum(max(max(c), r) for c, r in zip(counts, replays, strict=True))
    return dict(best_correct=best, including_repeats=extra, timing=details,
                matched4=upper([z[:4] for z in rows]),
                matched5=upper([z[:5] for z in rows]), expanded7=upper(rows))


def history(dataset, model):
    published = read(f"conversion/{dataset}/{model}.json")
    rows = [v for v in published["rows"] if not v["double"]]
    if (len(rows) != 12 or {(v["seed"], v["c"]) for v in rows} != {(s, c) for s in SEEDS for c in range(3)}
            or [v["seed"] for v in published["meta"]] != list(SEEDS)
            or any(v["debug"] or v["commit"] != "24fa4963b4e96538c679694d6b4acf81d9788fe6"
                   or v["dataset"] != dataset or v["model"] != model for v in published["meta"])):
        raise ValueError("验证档案不符")
    if model == "gin":
        for meta in published["meta"]:
            x = read(f"attribution/debug/{dataset}/gin/seed{meta['seed']}.json")
            if any(x[k] != meta[k] for k in ("weights_sha256", "calibration_sha256", "teacher_commit")):
                raise ValueError("验证和调试来源不符")
    out = {}
    for step in ("1", "2", "4", "8", "16", "32"):
        trios = [[v["methods"][g][step] for g in GROUPS] for v in rows]
        if not all(len({x["q"] for x in trio}) == 1 for trio in trios):
            raise ValueError("分位数未对齐")
        c, d, r = (mean(x["error"] for x in col) for col in zip(*trios, strict=True))
        out[step] = dict(degree=100*(1-d/c), random=100*(1-r/c),
                         correct_pct=mean(row[1]["accuracy"] for row in trios))
    return out


def audit():
    training = {d: six(d) for d in DATA}
    validation = {m: {d: history(d, m) for d in DATA} for m in ("gin", "mlp")}
    combined = {m: {t: {g: mean(group[d][t][g] for d in DATA) for g in ("degree", "random")}
                       for t in group[DATA[0]]} for m, group in validation.items()}
    limits = {k: mean(v[k]["degree"] for v in training.values()) for k in ("matched4", "matched5", "expanded7")}
    return dict(training=training, validation=validation, validation_mean=combined, training_limits=limits)


if __name__ == "__main__":
    print(json.dumps(audit(), default=float, indent=2, allow_nan=False))
