"""04f/04g 只读复核。直接从原件复算，不调用实验或汇总程序。"""
import argparse
import json
import math
from collections import Counter, defaultdict
from datetime import UTC, datetime
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from statistics import mean

import numpy as np
import torch
from audit_gin_intervals import verify

BASE = Path("results")
OLD = BASE / "gin-verify/fair"
F = BASE / "gin-mechanism"
G = BASE / "gin-transfer"
OUT = BASE / "gin-relay"
FAILED = "gin-spost-s801-T8"
# 交接记录的 UTC 分钟。只分段统计时间，组别和成绩不按此截断。
HANDOFF = int(datetime(2026, 12, 25, 14, 5, tzinfo=UTC).timestamp()) * 10**9
INIT = "a909919aad30090489d6f66496aaf00aa7410e9e5961b9bf2d08d6a97b890bbb"
LAUNCH = "58671dab08cfc691d80ea93afca6fd02509c0f6f5491a29a0f24b3a12db23c66"
TRAIN_E = "0c1dba6f5d34e3c583bd4c825ce4a3b505fcd01b"
PREVIOUS_F = "8d658dfec80ea9cace22da84d603b5c78cedc635"
TRAIN_F = "5b1bd46bd3f497c6e7081a92571782687949e506"
ARCHIVE_F = "259d48424e6644df9f82a8d9d074bbff97c65a2d"
TRAIN_G = "3c00cba9ac9916bb462387f94f2f2c2fa65d89d5"
# 运行版本的 released(1, TRAIN_G)，在读取迁移分数前从已锁定的交接规则计算。
RELEASE_G = "f095c26e797c9f8883275e6cc6b0b591637ede4b20779dbae3b2b8598e5b71f0"


def read(path):
    return json.loads(path.read_bytes())


def fingerprint(data):
    return sha256(data).hexdigest()


def content(obj):
    return fingerprint(json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode())


def require(ok, tag):
    if not ok:
        raise ValueError(f"接力核对失败 {tag}")


@lru_cache(maxsize=6)
def states(seed):
    """从独立 CPU 生成器模拟锁定版本的 DataLoader 与 RandomSampler，不读取数据。"""
    stream = torch.Generator().manual_seed(seed)
    result = []
    for _ in range(1000):
        torch.empty((), dtype=torch.int64).random_(generator=stream)  # 迭代器 base_seed
        torch.randperm(45000, generator=stream)
        torch.randperm(45000, generator=stream)  # 余数为零时仍生成一次再取空切片
        result.append(fingerprint(stream.get_state().numpy().tobytes()))
    return result


def schedule(row):
    key = row["key"]
    history = row["history"]
    batch, seed = row["batch_size"], row["job"]["seed"]
    epochs = len(history)
    require(epochs == row["epochs"] and 0 < epochs <= row["epochs_limit"], key)
    require(row["shuffle"] == states(seed)[:epochs], key+" shuffle")
    require(row["split_seed"] == 42 and row["selection"] == "first_best_validation", key)
    strong = batch == 16
    require((batch, row["epochs_limit"], row["warmup"]) ==
            ((16, 200, 5) if strong else (128, 1000, 0)), key)
    lr = .001 * row["params"]["factor"]
    require(lr == row["config"]["lr"] and (lr == .001 if strong else lr in (.002, .004)), key)
    require(row["params"]["decay"] == {.001: 1e-5, .002: 1e-4, .004: 0}[lr], key)
    best_loss, bad = math.inf, 0
    for step, z in enumerate(history):
        if strong:
            lr = .001 * (max(1e-6, step/5) if step < 5 else (1 + math.cos(math.pi*(step-5)/195))/2)
        require(z["epoch"] == step+1 and math.isclose(z["lr"], lr, rel_tol=1e-10), f"{key} lr {step+1}")
        for split, n in (("train", 45000), ("val", 5000)):
            score, loss = z[split+"_score"], z[split+"_loss"]
            require(0 <= score <= 100 and score == round(score*n/100)*100/n, key+" "+split)
            require(0 <= loss < math.inf and 0 < z[split+"_seconds"] < math.inf, key)
        if not strong:
            if z["val_loss"] < best_loss * (1 - 1e-4):
                best_loss, bad = z["val_loss"], 0
            else:
                bad += 1
                if bad > 10:
                    lr, bad = lr/2, 0
            require((lr < 1e-5) == (step+1 == epochs), key+" stop")
    # 本批标准档全部应由学习率而非 12 小时预算或 1000 轮上限停止。
    require(epochs == 200 if strong else epochs < 1000 and row["elapsed_seconds"] < 43200, key)
    selected = max(history, key=lambda z: z["val_score"])
    require((selected["epoch"], selected["val_score"]) == (row["selected_epoch"], row["val_score"]), key+" best")
    return epochs * math.ceil(45000/batch)


def bits(record):
    data = bytes.fromhex(record["bits"])
    require(len(data) == 625 and int.from_bytes(data, "little").bit_count() == record["correct"], "验证位图")
    return np.unpackbits(np.frombuffer(data, dtype=np.uint8), bitorder="little")


def replay(root, key, record, row, entry):
    target = round(row["val_score"]*50)
    initial = bits(record["val"])
    delta = int(initial.sum()) - target
    require(abs(delta) <= 1 and bool(delta) == ("replay" in entry), key)
    if not delta:
        return None
    path = root/"replays"/(key+".json")
    require(fingerprint(path.read_bytes()) == entry["replay"], key)
    repeated = read(path)
    passes = repeated["passes"]
    require(repeated["state_unchanged"] and [x["index"] for x in passes] == list(range(1, 11)), key)
    require(len({x["inputs"] for x in passes}) == 1 and repeated["card"] == record["card"], key)
    require(len({x["logits"] for x in passes}) > 1 and repeated["probe"] == entry["probe"], key)
    changes = [int(np.count_nonzero(bits(step) != initial)) for step in passes]
    diff = [x["correct"]-target for x in passes]
    require(max(map(abs, diff)) <= 1 and (0 not in diff) == (key == FAILED), key)
    return dict(first=delta, repeats=diff, changed_from_first=changes)


def active(periods):
    events = sorted((t, v) for start, end in periods for t, v in ((start, 1), (end, -1)))
    length = last = count = peak = 0
    for point, change in events:
        if count:
            length += point-last
        last, count = point, count+change
        peak = max(peak, count)
    require(peak <= 8 and count == 0, "同卡进程数")
    return dict(peak=peak, hours=length/3.6e12)


def provenance(root, metadata, seal, g):
    expected = TRAIN_G if g else TRAIN_F
    plan = "0ae656f3667e78a4c7cf048acc144bd0ab1f5ff2" if g else "22031dc0b871025d0cac3c31b2bcfc1aab035253"
    require(metadata["commit"] == expected and metadata["anchor_commit"] == TRAIN_E, "训练版本")
    require(metadata["plan_commit"] == plan, "方案版本")
    require(metadata["inputs"] == "f5e27c860b3ec4f4e41319d81f136a5c44370faf91ce908cd102937dfb1ec9d1", "输入")
    if g:
        proof = root/"release"/"1.json"
        require(list(proof.parent.iterdir()) == [proof] and not proof.parent.is_symlink()
                and not proof.is_symlink(), "04g 准入文件")
        require(content(read(proof)) == RELEASE_G and read(proof) == metadata["handover"], "04g 交接内容")
        require(seal["release"] == {"1": fingerprint(proof.read_bytes())}, "04g 交接封存")
        return {}
    require(seal["archive_commit"] == ARCHIVE_F and seal["verified"] == 191
            and seal["status"] == "sealed_with_quarantine", "04f 归档")
    require(read(root/"previous.json")["commit"] == PREVIOUS_F, "04f 旧登记")
    forward = read(root/"forward.json")
    require(forward["commit"] == ARCHIVE_F and forward["training_commit"] == TRAIN_F
            and forward["plan_commit"] == "0810b13a16b89bd044831cf94dc848b84da006cd", "前向版本")
    for field in ("seal", "registration", "anchors"):
        require(fingerprint((root/(field+".json")).read_bytes()) == forward[field], "前向 "+field)
    targets = {k for k in seal["files"] if k.split("-")[1] in ("grid", "rate")}
    require(len(targets) == 22 and targets == forward["weights"].keys() == forward["records"].keys(), "前向范围")
    return forward["weights"]


def audit(root, name, groups, samples):
    metadata, seal = read(root/"registration.json"), read(root/"seal.json")
    receipt = read(OUT/f"server-{name}.json")
    source = Path(__file__).with_name("audit_gin_server.py").read_bytes()
    require(fingerprint(source.replace(b"\r\n", b"\n")) == receipt["auditor_lf_sha256"], name+" 核查程序")
    g = root == G
    require(content(metadata) == seal["registration"], name+" registration")
    require(fingerprint((root/"seal.json").read_bytes()) == receipt["seal"], name+" seal")
    forward_weights = provenance(root, metadata, seal, g)
    if g:
        require(content(metadata["matrix"]) == INIT, "04g 初值矩阵")
        launch = Path("scripts/launch_gin_transfer.sh").read_bytes()
        require(fingerprint(launch.replace(b"\r\n", b"\n")) == LAUNCH, "04g 启动脚本")
        require(receipt["counts"]["embedded"] == dict(g4g_first=LAUNCH, g4g_last=LAUNCH),
                "04g 服务器内嵌启动器")
    else:
        require(set(seal["quarantine"]) == {FAILED}, "04f 隔离")
        require(seal["progress"]["scripts"] == receipt["counts"]["script_hashes"], "04f 批脚本")
    manifest, repeats, windows = {}, {}, defaultdict(list)
    steps, counts, handoff = Counter(), Counter(), Counter()
    seconds, tied = 0, 0
    for key, entry in sorted(seal["files"].items()):
        fp = root/"probes"/(key+".json")
        p = read(fp)
        family, variant, ident, _ = key.split("-")
        seed = int(ident[1:])
        fresh = key == p["training_key"]
        previous = not fresh and family == "gin" and (variant == "a" or seed <= 805)
        require(p["commit"] == (PREVIOUS_F if previous else metadata["commit"]), key+" 体检版本")
        if key in forward_weights:
            require(p["weights_sha256"] == forward_weights[key], key+" 前向权重")
        tr = (root if fresh else OLD)/"training"/(p["training_key"]+".json")
        t = read(tr)
        require(p["key"] == key and t["key"] == p["training_key"], key)
        require(t["job"]["seed"] == seed == p["case"]["seed"], key)
        require(t["commit"] == p["training_commit"] == metadata["commit" if fresh else "anchor_commit"], key)
        require(content(t) == p["training_sha256"] == entry["training"], key+" training")
        require(fingerprint(fp.read_bytes()) == entry["probe"], key+" probe")
        require((p["train"]["n"], p["val"]["n"]) == (45000, 5000), key)
        require(t["weights_sha256"] == p["weights_sha256"] and t["selected_epoch"] == p["selected_epoch"], key)
        manifest[key] = [fingerprint(tr.read_bytes()), entry["probe"], p["weights_sha256"], p["last_sha256"]]
        if g:
            require(metadata["matrix"][key]["init"] == t["init"], key+" init")
        else:
            require((entry["status"] == "quarantined") == (key == FAILED), key)
        if repeat := replay(root, key, p, t, entry):
            repeats[key] = repeat
        kind = "new" if fresh else "anchors"
        steps[kind] += schedule(t)
        counts[kind] += t["epochs"]
        if fresh:
            [card, start, stop], = t["windows"]
            require(card == t["card"] == p["card"] and start < stop <= p["start_ns"] < p["end_ns"], key)
            windows[str(card)].extend([(start, stop), (p["start_ns"], p["end_ns"])])
            seconds += t["elapsed_seconds"]
            tied += int(sum(z["val_score"] == t["val_score"] for z in t["history"]) > 1)
            if not g:
                handoff["completed" if stop <= HANDOFF else "running" if start < HANDOFF else "later"] += 1
        # 失败组的六份记录照常核对，整组均不进入探索性比较。
        if variant != "spost":
            require(seed not in groups[family, variant], key)
            groups[family, variant][seed] = (p, t)
            masks = [bits(p["val"])]
            if repeat:
                masks.extend(bits(z) for z in read(root/"replays"/(key+".json"))["passes"])
            samples[family, variant, seed] = (round(t["val_score"]*50), p["train"]["correct"],
                                             np.stack(masks).astype(np.int16))
    require(len(manifest) == receipt["models"] == (10 if g else 192), name)
    for slot in (2, 3):
        require(len({item[slot] for item in manifest.values()}) == len(manifest), name+" 权重或断点重复")
    require(content(manifest) == receipt["model_manifest"], name+" manifest")
    require(steps == receipt["steps"] and counts["new"] == receipt["total_epochs"], name+" steps")
    log = receipt["counts"]
    require(log["alarms"] == ([] if g else [["g4f_main0", "snn-0.log"]])
            and log["skipped"] == (0 if g else 4), name+" 异常与跳过")
    require(log["starts"] == log["completions"] == (10 if g else 170), name)
    require(log["verified"] == (10 if g else 169) and log["epoch_lines"] == counts["new"], name)
    require(set(windows) == ({"1"} if g else {"0", "1"}), name)
    times = [x for card in windows.values() for x in card]
    return dict(epochs=dict(counts), updates=dict(steps), tied_best=tied, handoff=dict(handoff), rechecks=repeats,
                contrasts=verify(g, samples, read(root/"summary.json")),
                process_hours=seconds/3600, span_hours=(max(b for a, b in times)-min(a for a, b in times))/3.6e12,
                train_and_probe={k: active(v) for k, v in windows.items()})


def trends(rows):
    def averages(numbers):
        return {metric: mean(mean(x[metric] for x in h) for h in numbers)
                for metric in ("train_score", "val_score", "val_loss", "lr")}
    histories = [r["history"] for p, r in rows]
    require(all(len(h) >= 100 for h in histories), "共同轮次")
    return dict(best_epoch=mean(t["selected_epoch"] for p, t in rows),
                first_train_loss=mean(h[0]["train_loss"] for h in histories),
                best_logit_rms=mean(p["val"]["logit_rms"] for p, _ in rows),
                best_train=mean(p["train"]["correct"] for p, t in rows)/450,
                best_val=mean(round(t["val_score"]*50) for p, t in rows)/50,
                e01_20=averages([h[:20] for h in histories]), e91_100=averages([h[90:100] for h in histories]),
                last10=averages([h[-10:] for h in histories]))


def contrast(old, a, b):
    def rate(x, y):
        off = ~np.eye(len(x), dtype=bool)
        return float((x[:, None, :] != y[None, :, :])[off].mean())*100

    def extra(x, y):
        return rate(x, y) - (rate(x, x)+rate(y, y))/2

    fixed = ((old == 0) & (a == 1), (old == 0) & (b == 1))
    return dict(fixes=[int(x.sum())/len(old) for x in (*fixed, fixed[0] & fixed[1])],
                cross=rate(a, b), within=[rate(a, a), rate(b, b)], excess=extra(a, b),
                leave_one_out=[extra(np.delete(a, i, axis=0), np.delete(b, i, axis=0)) for i in range(len(old))])


def branch(rows, spike):
    ratios = []
    for i in range(5):
        values = []
        for p, _ in rows:
            act = p["activities"]
            name = f"blocks.{i}.act.0"
            layer = act["layers"].get(name) or act["layers"][name+".activation"]
            # IF 残差加法用逐步二值脉冲。此时 E[y²]=E[y]，不能用时间均值的 RMS 代替。
            rms = math.sqrt(layer["mean"]) if spike else layer["rms"]
            values.append(rms / act["blocks"][str(i)]["input"])
        ratios.append(mean(values))
    return ratios


def occupancy(rows, family, spike):
    """按模型合并每个节点和通道的计数，再在随机种子间等权平均。排除分类头。"""
    records = []
    for p, _ in rows:
        acts = p["activities"]
        block = {k.removesuffix(".activation"): v for k, v in acts["layers"].items() if k.startswith("blocks.")}
        out = [item for k, item in block.items() if k.endswith(".mlp.5" if family == "gin" else ".act.0")]
        require(acts["graphs"] == 512 and (len(block), len(out)) == ((8, 4) if family == "gin" else (20, 5)),
                "激活层数")
        record = {}
        for label, layers in (("nodes", list(block.values())), ("residual", out)):
            count = sum(item["n"] for item in layers)
            silent = sum(item["silent"] for item in layers)
            require(0 <= silent < count, "活动计数")
            record[label+"_zero"] = silent*100/count
            if spike:
                hist = [sum(item["histogram"][j] for item in layers) for j in range(9)]
                require(hist[0] == silent and sum(hist) == count and min(hist) >= 0, "发放次数")
                total = sum(i*x for i, x in enumerate(hist))
                record[label+"_step_zero"] = 100-100*total/(8*count)
                record[label+"_active_spikes"] = total/(count-silent)
                record[label+"_active_once"] = hist[1]*100/(count-silent)
        records.append(record)
    return dict(average={key: mean(r[key] for r in records) for key in records[0]}, by_seed=records)


def fixed_windows(groups):
    """三套优化配置下各自比较 IF 与 ReLU，同编号、同轮次。仅作探索。"""
    windows = {"e01_20": (0, 20), "e91_100": (90, 100), "e101_130": (100, 130)}
    result = {}

    def average(rows, seed, metric, label):
        start, end = windows[label]
        h = rows[seed][1]["history"][start:end]
        require(len(h) == end-start, label)
        return mean(x[metric] for x in h)

    for spike, relu in (("reverse", "a"), ("s", "common"), ("sstrong", "astrong")):
        left, right = groups["gin", spike], groups["gin", relu]
        require(sorted(left) == sorted(right) == list(range(801, 807)), "同轮配对")
        values = {}
        for label in windows:
            values[label] = {}
            for metric in ("train_score", "val_score", "val_loss"):
                diffs = [average(left, s, metric, label)-average(right, s, metric, label) for s in sorted(left)]
                values[label][metric] = dict(mean=mean(diffs), positive=sum(x > 0 for x in diffs),
                                             negative=sum(x < 0 for x in diffs))
        result[spike+"-"+relu] = values
    return result


def at_training_level(groups):
    """探索性配对。任一侧未达到就保留缺口，不用其余编号代替整组。"""
    def first(history, width, target):
        for end in range(width, len(history)+1):
            window = history[end-width:end]
            if sum(round(z["train_score"]*450) for z in window) >= 450*target*width:
                return [end, mean(z["train_score"] for z in window), mean(z["val_score"] for z in window)]
        return None

    comparisons = [("gin", "reverse", "a"), ("gin", "s", "common"), ("gin", "sstrong", "astrong"),
                   ("gin", "sd10", "ad10"), ("gin", "scale", "common"), ("gin", "clip", "scale"),
                   ("gin", "grid", "clip"), ("gin", "s", "grid"),
                   ("plus", "snodrop", "anodrop"), ("plus", "s", "a"), ("plus", "snorm", "anorm")]
    output = {}
    for family, left, right in comparisons:
        seeds = list(range(801, 807 if family == "gin" else 806))
        require(all(sorted(groups[family, k]) == seeds for k in (left, right)), "拟合水平比较缺组")
        items = {}
        for target, width in ((65, 1), (65, 5), (65, 10), (70, 5), (72, 5)):
            pairs = {}
            for s in seeds:
                pairs[s] = [first(groups[family, k][s][1]["history"], width, target) for k in (left, right)]
            missing = [seed for seed, pair in pairs.items() if None in pair]
            stats = dict(not_reached=missing)
            if not missing:
                diff = np.array(list(pairs.values()))
                delta = diff[:, 0]-diff[:, 1]
                stats.update(epochs=diff[:, :, 0].mean(0).tolist(), training_delta=float(delta[:, 1].mean()),
                             validation_delta=float(delta[:, 2].mean()), by_seed=delta[:, 2].tolist())
            items[f"target{target}_width{width}"] = stats
        output[f"{family}-{left}-{right}"] = items
    return output


def compare(groups):
    f = read(F/"summary.json")["groups"]
    g = read(G/"summary.json")["groups"]
    curves, amplitude, hits, activity = {}, {}, {}, {}
    for (family, variant), data in groups.items():
        expected = list(range(801, 807 if family == "gin" else 806))
        require(sorted(data) == expected, variant+" seeds")
        pairs = [data[s] for s in expected]
        key = family+"-"+variant
        values = trends(pairs)
        source = g if variant in ("anorm", "snorm") else f[family]
        for field, value in (("train", values["best_train"]), ("val", values["best_val"]),
                             ("val10", values["last10"]["val_score"]), ("epoch", values["best_epoch"])):
            require(math.isclose(source[variant][field], value, abs_tol=1e-10, rel_tol=0), key+" "+field)
        curves[key] = values
        if variant in ("a", "s", "common", "reverse", "ad10", "sd10", "ad20", "astrong", "sstrong",
                       "snodrop", "anodrop", "snorm", "anorm"):
            spike = variant in ("s", "sd10", "sstrong", "snodrop", "reverse", "snorm")
            activity[key] = occupancy(pairs, family, spike)
        if family == "plus" and variant in ("a", "s", "scale", "clip", "anorm", "snorm"):
            amplitude[variant] = branch(pairs, variant in ("s", "snorm"))
        if family == "gin" and variant in ("a", "reverse", "ad10", "ad20"):
            hits[variant] = np.stack([bits(p["val"]) for p, _ in pairs])
    return dict(curves=curves, branch_rms_ratio=amplitude, windows=fixed_windows(groups), occupancy=activity,
                matched=at_training_level(groups),
                reverse_ad10=contrast(hits["a"], hits["reverse"], hits["ad10"]),
                ad10_ad20=contrast(hits["a"], hits["ad10"], hits["ad20"]))


def scalar_derivative(threshold, steps):
    """恒定输入。在软重置处保留替代导数，独立计算对八步或十六步平均输出的影响。"""
    x = np.linspace(-threshold/2, 1.5*threshold, 4001)
    v, dv, total = np.zeros_like(x), np.zeros_like(x), np.zeros_like(x)
    for _ in range(steps):
        h, dh = v+x, dv+1
        ds = dh/(1+(np.pi*(h-threshold))**2)
        v, dv = h-threshold*(h >= threshold), dh-threshold*ds
        total += ds
    return total/steps


def diagnostic():
    estimates = {}
    for th in (2, 4):
        for steps in (8, 16):
            grad = scalar_derivative(th, steps)
            estimates[f"threshold{th}_T{steps}"] = dict(min=round(float(grad.min()), 6),
                                                       max=round(float(grad.max()), 6),
                                                       outside_unit=int((np.abs(grad) > 1).sum()))
    records = read(F/"forward.json")["records"]
    result = {}
    for precision in ("fp32", "fp64"):
        items = [z[precision] for z in records.values()]
        require(len(items) == 22 and all(x and x["graphs"] == 512 for x in items), precision)
        total = {}
        for mode in ("same", "cascade"):
            cells = [x for r in items for x in r[mode]["layers"].values()]
            total[mode] = dict(elements=sum(v["n"] for v in cells), unequal=sum(v["unequal"] for v in cells))
        total["prediction_changes"] = sum(x["different_predictions"] for x in items)
        total["nonzero_logit_differences"] = sum(x["max_abs"] != 0 for x in items)
        total["max_abs"] = max(x["max_abs"] for x in items)
        result[precision] = total
    return dict(single_neuron_grid=estimates, forward=result)


def other_architectures():
    """旧筛查。对齐 41、95 和选轮统计，仅用原有逐轮训练与验证分。"""
    result = {}
    for data, name, t in (("cifar10-sp", "gcn", 8), ("cifar10-sp", "gcn", 4),
                          ("cifar10-sp", "monet", 4), ("mnist-sp", "gcn", 8)):
        comparisons = {}
        for seed in (41, 95):
            ch = BASE/"stage0/teachers"/data/name/f"seed{seed}.json"
            sp = BASE/"direct/trained"/data/name/f"T{t}"/f"seed{seed}.json"
            a, b = read(ch), read(sp)
            require(a["seed"] == b["seed"] == seed and a["commit"] == "0c695b57189e743a52334c3b32369fbbf9796e5e"
                    and b["commit"] == "42eaf7f901847e85d5f952eaef3855ca089909ba", "旧筛查编号或版本")
            require(all(a[k] == b[k] for k in ("archive_sha256", "split_seed", "parameters", "metric", "batch_size")),
                    "旧筛查划分或容量")
            lengths = [len(x["history"]) for x in (a, b)]
            require(min(lengths) >= 100, "旧筛查轮数")
            comparisons[str(seed)] = dict(
                lengths=lengths, lr=[x["history"][0]["lr"] for x in (a, b)],
                best=[max(z["val_score"] for z in x["history"]) for x in (a, b)],
                first100=[max(z["val_score"] for z in x["history"][:100]) for x in (a, b)],
                **{k: [mean(z[k] for z in x["history"][90:100]) for x in (a, b)]
                   for k in ("train_score", "val_score")})
        result[f"{data}-{name}-T{t}"] = comparisons
    return result


def candidate_base(summary):
    """只应用 04g-next-candidate 的事前分支规则，结果不构成后续实验许可。"""
    if summary["goal"] == "both":
        return dict(candidate=None, reason="already_met")
    gain, check = summary["tests"][:2]
    require((gain["key"], check["key"]) == ("gain", "interaction"), "04g 比较次序")
    keys = ("uniform", "envelope")
    floors = {test: {"adjusted": gain[test]["adjusted"][0],
                     **{k: gain["sensitivity"][k][test][0] for k in keys}}
              for test in ("welch", "crossed")}
    flagged = set(check["flagged"])
    for k in keys:
        flagged.update(check["sensitivity"][k]["flagged"])
    keep = not flagged and all(v > 0 for low in floors.values() for v in low.values())
    return dict(candidate="04g" if keep else "04e", lower=floors, flagged=sorted(flagged))


def observations(groups, report):
    """按原始整数核对普通版增量、每次观测和第一次达到的在线训练水平。"""
    series, entries = {}, {}
    for variant in ("s", "a", "anorm", "snorm"):
        series[variant] = []
        for seed, (p, t) in sorted(groups["plus", variant].items()):
            h = t["history"]
            val = round(t["val_score"]*50)
            reached = {}
            for target in (70, 72):
                windows = [h[i-5:i] for i in range(5, len(h)+1)]
                counts = [sum(round(x["train_score"]*450) for x in w) for w in windows]
                pos = next((i for i, c in enumerate(counts) if c >= target*2250), None)
                reached[str(target)] = (None if pos is None else
                                        dict(epoch=pos+5, val=mean(x["val_score"] for x in windows[pos])))
            passes = []
            root = G if variant in ("anorm", "snorm") else F
            if val != p["val"]["correct"]:
                passes = read(root/"replays"/(p["key"]+".json"))["passes"]
            masks = np.stack([bits(p["val"]), *(bits(a) for a in passes)])
            entries[p["key"]] = dict(seed=seed, arm=variant, selected=t["selected_epoch"], val=val/50,
                                     train=p["train"]["correct"]/450, val10=mean(z["val_score"] for z in h[-10:]),
                                     reached=reached, first_difference=p["val"]["correct"]-val,
                                     rechecks=[x["correct"]-val for x in passes],
                                     disputed=int((masks.min(0) != masks.max(0)).sum()))
            series[variant].append(val)
    require(entries == report["observations"], "04g 逐项体检和训练水平")
    ordinary = np.subtract(series["anorm"], series["a"])
    require(int(ordinary.sum())/250 == report["ordinary_gain"], "04g 普通增量")
    return candidate_base(report)


def compute():
    require(all((d/"seal.json").is_file() and not (d/"seal.json").is_symlink() for d in (F, G)), "先完成两端封存")
    groups, samples = defaultdict(dict), {}
    first = audit(F, "04f", groups, samples)
    second = audit(G, "04g", groups, samples)
    times = [read(OUT/f"server-04{letter}.json")["timing"] for letter in "fg"]
    last_core = max(t for k, t in times[0].items() if k.endswith("_exit") and "second" not in k)
    require(last_core < times[1]["registered"] < times[1]["sealed"], "交接次序")
    require(all(times[1][f"g4g_{w}_exit"] <= times[1]["sealed"] for w in ("first", "last")), "退出时间")
    return dict(mechanism=first, transfer=second, pilots=other_architectures(),
                candidate_rule=observations(groups, read(G/"summary.json")), **diagnostic(), **compare(groups))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    output = OUT/"summary.json"
    text = json.dumps(compute(), allow_nan=False, indent=2, sort_keys=True) + "\n"
    if args.check:
        require(output.read_bytes() == text.encode(), "复算不一致")
    else:
        with output.open("x", encoding="utf8", newline="\n") as f:
            f.write(text)
    print("核对完成", output)
