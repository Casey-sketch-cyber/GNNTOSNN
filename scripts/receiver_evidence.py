"""只读已公开的 03a 至 03e JSON。复算差异、层次和计数，不装入模型。"""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

DIR = Path("results/stage1")
ROOT = DIR/"receiver-timing"
CELLS = ("mnist-sp/gin", "cifar10-sp/gin")
SITES = tuple(f"blocks.{i}.mlp.{j}" for i in range(4) for j in (2, 5))


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(ok):
    if not ok:
        raise ValueError("公开记录不一致")


def evidence(cell, number, phase, gate):
    check(phase == "100")
    records, details = [], []
    cpu = read(ROOT/f"check-{number}.json")
    precision = {}
    sums = {k: [] for k in "AMRJ"}
    before_readout, repeat, replay = [], [], []
    published = read(DIR/"pool-threshold/published-100.json")
    for seed in (41, 95, 12, 35):
        suffix = Path(cell)/f"seed{seed}.json"
        r = read(ROOT/phase/suffix)
        old_file = DIR/"attribution/debug"/suffix
        old = read(old_file)
        table_file = DIR/"if-threshold/100"/suffix
        table = read(table_file)
        repeat_path = DIR/"pool-threshold/100"/suffix
        check(digest(repeat_path) in published)
        prior = read(repeat_path)
        check(prior["node_sha256"] == digest(table_file) and prior["input_sha256"] == r["input_sha256"])
        check(table["previous_sha256"] == digest(old_file) and r["node_sha256"] == digest(table_file))
        for key in ("seed", "cell", "steps", "count", "indices_sha256", "calibration_sha256",
                    "weights_sha256", "archive_sha256", "graphs_sha256", "config_sha256", "versions"):
            check(r[key] == old[key] == table[key])
        check(table["input_sha256"] == r["input_sha256"])
        for c, (x, src, t) in enumerate(zip(r["rows"], old["rows"], table["rows"], strict=True)):
            check(x["c"] == src["c"] == t["c"] == c and x["q"] == src["q"] == t["q"])
            check(t["locked"]["file_sha256"] == x["source"] and x["cal_graph_sha256"] == t["cal_graph_sha256"])
            a = src["methods"]["A"]["channel"]
            check(a == t["old"]["channel"])
            check(all(x["archive"][k] == a[k] for k in ("accuracy", "drop", "error", "centered_error", "agreement")))
            nx = x["arms"]["A"]["score"]
            legacy, archived = x["legacy_offset"], x["archive"]
            by_metric = {k: [archived[k], legacy[k], nx[k]]
                         for k in ("teacher", "correct", "matches", "error", "centered_error")}
            row = prior["rows"][c]
            check(row["locked"]["old"]["channel"] == x["source_channel"] and row["c"] == c
                  and row["cal_graph_sha256"] == x["cal_graph_sha256"] and row["old"]["channel"] == a)
            replay.append([a["error"], row["replayed"]["old"], legacy["error"]])
            # 首处所有臂均不调整。相同输入、参数、阈值下直接观察运行间波动。
            first = [x["arms"][arm]["layers"][SITES[0]] for arm in "AMRJ"]
            repeat.append([layer["events"] for layer in first])
            flag_bounds = []
            for k in SITES:
                pos = x["arms"]["A"]["layers"][k]
                # 03a 统计末电位标记。03e 统计次数另存与末电位标记不一致的总数。
                # 用三角不等式扣除由口径造成的全部可能差异。
                out = []
                for flag, field in (("early", "over"), ("late", "under")):
                    raw = a["layers"][k][flag]*pos["positions"]
                    check(abs(round(raw)-raw) <= 1e-6)
                    out.append(max(0, abs(round(raw)-pos[field])-pos[field+"_disagree"]))
                flag_bounds.append(out)
            before_readout.append(flag_bounds)
            details.append(dict(seed=seed, c=c, offset_delta=x["offset_delta"], metrics=by_metric,
                                old_replay_03c=row["replayed"]["old"], first_events_AMRJ=repeat[-1],
                                min_flag_count_differences=flag_bounds))
            if seed == 41 and c == 0:
                for arm, v in x["gap"].items():
                    d = x["arms"][arm]["score"]["error"] - cpu["comparison"]["arms"][arm]["error"]
                    check(v["error_delta"] == d)
                    precision[arm] = dict(changed=sum(v["code_differences"].values()),
                                          offset_max=v["offset_max"], error_delta=d)
            for arm in sums:
                sums[arm].append(x["arms"][arm])
            records.append(x)
    check(len(records) == 12)
    per_site = [[sum(row[i][f] for row in before_readout) for f in (0, 1)] for i in range(8)]
    audit = dict(columns=["03a", "03e_A_with_03b_offset", "03e_A"], paired=details, precision=precision,
                 min_flag_count_differences=per_site,
                 rows_with_layer_difference=sum(any(max(pair) for pair in row) for row in before_readout))
    for key in ("teacher", "correct", "matches", "error", "centered_error"):
        v = [d["metrics"][key] for d in details]
        audit[key] = dict(max_difference=max(abs(row[2]-row[0]) for row in v),
                          changed=sum(row[2] != row[0] for row in v),
                          offset_changed=sum(row[2] != row[1] for row in v))
    audit["same_source"] = dict(equal_E=sum(y == z for _, y, z in replay),
                                same_sign=sum((y-x)*(z-x) > 0 for x, y, z in replay),
                                max_E_difference=max(abs(y-z) for _, y, z in replay),
                                max_03c_archive=max(abs(y-x) for x, y, _ in replay),
                                max_03e_legacy_archive=max(abs(z-x) for x, _, z in replay),
                                first_events_changed=sum(len(set(a)) > 1 for a in repeat),
                                max_first_event_range=max(max(a)-min(a) for a in repeat))
    arms = {}
    for a, items in sums.items():
        total = gate["scores"][cell]["total"][a]
        for key in ("correct", "teacher", "matches"):
            check(sum(x["score"][key] for x in items) == total[key])
        layer_rows = {}
        for k in SITES:
            ls = [x["layers"][k] for x in items]
            den = sum(x["positions"] for x in ls)
            cost = sum(48*x["final_sse"] + sum(x[f"prefix{i}_sse16"] for i in range(1, 4)) for x in ls)
            layer_rows[k] = dict(node_objective=cost/(48*den), final_mse=sum(x["final_sse"] for x in ls)/den,
                                 over=sum(x["over"] for x in ls)/den, under=sum(x["under"] for x in ls)/den,
                                 error=mean(x["error"] for x in ls), bias=mean(x["bias"] for x in ls))
        layers = [layer for x in items for layer in x["layers"].values()]
        bounds = {name: sum(x[name] for x in layers) for name in
                  ("boundary", "near_zero", "near_theta", "over_disagree", "under_disagree", "positions", "events")}
        correct = total["correct"]
        count_sse = sum(x["layers"][k]["final_sse"] for x in items for k in SITES[1:])
        check(total["final_sse"] == count_sse)
        ops = {mode: {op: sum(x["ops"][mode][op] for x in items) for op in ("add", "mac")}
               for mode in ("transform_first", "expanded")}
        cal = [r["cal"]["arms"][a] for r in records]
        work = {k: sum(x[k] for x in cal) for k in cal[0]}
        choices = [sum(r["locked"]["arms"][a]["histogram"][k][i] for r in records for k in SITES[1:])
                   for i in range(7)]
        changing = [r["layers"][k] for r in items for k in SITES[1:]]
        over = sum(v["over"] for v in changing)
        under = sum(v["under"] for v in changing)
        arms[a] = dict(correct=correct, layers=layer_rows, **bounds, ops=ops, cal=work,
                       histogram=choices, fraction_most_delayed=choices[-1]/sum(choices),
                       over=over, under=under, over_share=over/(over+under),
                       forward_seconds=sum(x["forward_seconds"] for x in items),
                       max_abs=max(x["max_abs"] for x in layers), max_scaled=max(x["max_scaled"] for x in layers))
    differences = read(ROOT/"paired-100.json")[cell]
    by_image = {}
    for j, arm in enumerate("AMR"):
        col = [x[j] for x in differences]
        check(sum(col) == arms["J"]["correct"]-arms[arm]["correct"])
        by_image["J-"+arm] = dict(positive=sum(x > 0 for x in col), zero=col.count(0),
                                  negative=sum(x < 0 for x in col))
    def integer_cost(item, arm, key):
        layer = item["arms"][arm]["layers"][key]
        return 48*layer["final_sse"] + sum(layer[f"prefix{j}_sse16"] for j in range(1, 4))

    comparisons = {}
    for k in SITES[1:]:
        diffs = [integer_cost(x, "J", k)-integer_cost(x, "M", k) for x in records]
        comparisons[k] = dict(lower=sum(v < 0 for v in diffs), higher=sum(v > 0 for v in diffs),
                              equal=diffs.count(0))
    return dict(replay=audit, arms=arms, by_image=by_image, node_objective_J_vs_M=comparisons,
                M_more_correct_than_J=sum(m["score"]["correct"] > j["score"]["correct"]
                                          for m, j in zip(sums["M"], sums["J"], strict=True)))


def derive():
    manifest = read(ROOT/"published-100.json")
    for path, value in manifest["files"].items():
        check(digest(ROOT/path) == value)
    gate = read(ROOT/"gate-100.json")
    check(gate["trigger"] is False and gate["stable"] is True and gate["verdict"]["passed"] is False)
    check(not (ROOT/"101").exists() and not (ROOT/"queue-101.json").exists())
    return dict(commit=gate["commit"], source=digest(ROOT/"published-100.json"),
                site_order=list(SITES), flag_order=["early", "late"],
                cells={c: evidence(c, i, "100", gate) for i, c in enumerate(CELLS)},
                confirmation=None, confirmation_reason="种子 100 的分类与对照增量未通过，未触发 101")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    out = ROOT/"evidence.json"
    data = derive()
    if cli.parse_args().write:
        with out.open("x", encoding="utf8", newline="\n") as f:
            json.dump(data, f, allow_nan=False, ensure_ascii=False, indent=1)
            f.write("\n")
    check(read(out) == data)
    print("03e 的 24 份配对、读出前差异下界、两种运算统计、诊断读数复算一致")
