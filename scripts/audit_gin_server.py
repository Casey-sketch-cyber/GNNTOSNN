"""只用 CPU 核对服务器原件。OUT 是已封存的 04f 或 04g 目录。

仅在持有原始日志、模型及时间戳的服务器运行。只读本项目自己的受信任断点。
标准输出只含计数、摘要、退出批次与时间。无图数据、预测值或模型内容。
"""
import json
import os
from collections import Counter, defaultdict
from datetime import UTC, datetime
from hashlib import sha256
from math import ceil
from pathlib import Path

import torch

# 两个外层脚本的完整 SHA-256，另从服务器的原件提取其嵌入的启动器。
WAVES = {
    "g4g_first": "4e617b87d0c03615055f731c1e6280eb12f45585c42c878c01ad77a9808e37a3",
    "g4g_last": "416be903f330921e6481d93a7c679a9ba66696b857339d3259063c8bef8d1e2a",
}
LAUNCH = "58671dab08cfc691d80ea93afca6fd02509c0f6f5491a29a0f24b3a12db23c66"


def launcher(batch):
    data = batch.read_bytes()
    first, last = b"#!/usr/bin/env bash\n", b'date -u +"%F %T"\n'
    assert data.count(first) == 1 and data.endswith(last)
    inner = data[data.index(first):-len(last)]
    assert sha256(inner).hexdigest() == LAUNCH
    return LAUNCH


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    assert path.is_file() and path.resolve(strict=True) == path
    return sha256(path.read_bytes()).hexdigest()


def value_hash(d):
    return sha256(json.dumps(d, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()).hexdigest()


def utc(ns):
    return datetime.fromtimestamp(ns/1e9, UTC).isoformat(timespec="milliseconds")


def ckpt(folder, row, probe):
    key = row["key"]
    assert folder.is_dir() and folder.resolve(strict=True) == folder, key
    assert {p.name for p in folder.iterdir()} == {"best.pt", "last.pt"}, key
    last, best = folder / "last.pt", folder / "best.pt"
    assert digest(last) == probe["last_sha256"], key
    assert digest(best) == row["weights_sha256"] == probe["weights_sha256"], key
    state, selected = [torch.load(p, map_location="cpu", weights_only=True) for p in (last, best)]
    assert state["done"] is True
    assert all(row[name] == state[name] for name in ("selected_epoch", "history", "windows", "shuffle"))
    assert state["peak"] == row["peak_bytes"] and state["elapsed"] == row["elapsed_seconds"]
    assert all(row[k] == v for k, v in state["meta"].items())
    assert selected.keys() == state["best"].keys() == state["model"].keys()
    assert all(torch.equal(v, state["best"][k]) and torch.isfinite(v).all() for k, v in selected.items())
    assert all(torch.isfinite(v).all() for v in state["model"].values())
    assert sha256(state["rng"]["shuffle"].numpy().tobytes()).hexdigest() == row["shuffle"][-1]
    # 训练每批一次更新。eval 不应改变 BN 的计数器。
    epochs = row["epochs"]
    first = max(row["history"], key=lambda r: r["val_score"])
    assert first["epoch"] == row["selected_epoch"] == probe["selected_epoch"]
    assert first["val_score"] == row["val_score"] and epochs == len(row["history"])
    batch = row["batch_size"]
    steps = ceil(45000/batch)
    post = probe["case"].get("variant") in ("spost", "apost")
    layers = {105654: 12 if post else 8, 115330: 10, 117850: 26}[row["parameters"]]
    for model, n in [(state["model"], epochs), (selected, first["epoch"])]:
        tracked = [v.item() for k, v in model.items() if k.endswith("num_batches_tracked")]
        assert len(tracked) == layers, (key, len(tracked))
        assert set(tracked) == {n*steps}, (key, n, set(tracked))
    opt, sch = state["optimizer"], state["scheduler"]
    g, = opt["param_groups"]
    assert set(opt["state"]) == set(g["params"])
    assert {float(item["step"]) for item in opt["state"].values()} == {epochs*steps}
    assert sum(item["exp_avg"].numel() for item in opt["state"].values()) == row["parameters"]
    assert all(torch.isfinite(item[k]).all() for item in opt["state"].values()
               for k in ("exp_avg", "exp_avg_sq")), key
    assert sch["last_epoch"] == epochs and sch["_last_lr"] == [g["lr"]]
    assert g["weight_decay"] == row["params"]["decay"]
    assert g["decoupled_weight_decay"] == (batch == 16)
    assert (batch == 16 and g["lr"] == 0 and epochs == 200) or (batch == 128 and g["lr"] < 1.e-5)
    return epochs * steps


def verify_server(root, old):
    if not __debug__:
        raise RuntimeError("必须启用 Python 断言")
    torch.set_num_threads(1)
    assert root.resolve(strict=True) == root and (root/"seal.json").is_file()
    # 迁移实验需两边均封存，且不得在旧实验目录中取新分数。
    if root.name == "gnntosnn-04g-transfer":
        assert (root.parent/"gnntosnn-04f-mechanism-r1"/"seal.json").is_file()
    seal = read(root/"seal.json")
    g = root.name == "gnntosnn-04g-transfer"
    assert g or root.name == "gnntosnn-04f-mechanism-r1"
    assert len(seal["files"]) == (10 if g else 192)
    assert digest(root/"registration.json") == digest(root.parent/(root.name+".register.json"))
    assert seal["registration"] == value_hash(read(root/"registration.json"))
    stamps = {k: (root/k).stat().st_mtime_ns for k in ["registration.json", "seal.json"]}
    rows, hashes, steps, weights = {}, {}, Counter(), set()
    for key in sorted(seal["files"]):
        entry = seal["files"][key]
        pp = root/"probes"/(key+".json")
        assert digest(pp) == entry["probe"]
        p = read(pp)
        name = p["training_key"]
        fresh = name == key
        origin = root if fresh else old
        tr = origin/"training"/(name+".json")
        row = read(tr)
        assert row["key"] == name and p["key"] == key
        assert value_hash(row) == entry["training"] == p["training_sha256"]
        assert row["weights_sha256"] not in weights
        weights.add(row["weights_sha256"])
        updates = ckpt(origin/"models"/name, row, p)
        category = "new" if fresh else "anchors"
        steps[category] += updates
        hashes[key] = (digest(tr), digest(pp), p["weights_sha256"], p["last_sha256"])
        if fresh:
            rows[key] = row
            [card, start, stop], = row["windows"]
            assert stamps["registration.json"] <= start < stop <= tr.stat().st_mtime_ns + 2_000_000_000
            assert stop <= p["start_ns"] < p["end_ns"] <= stamps["seal.json"]
            assert card == row["card"] == p["card"]
            assert max(tr.stat().st_mtime_ns, pp.stat().st_mtime_ns) <= stamps["seal.json"]
    assert len(rows) == (10 if g else 170)
    assert {p.name for p in (root/"models").iterdir()} == set(rows)
    assert {p.stem for p in (root/"training").iterdir()} == set(rows)
    assert not list(root.rglob("*test*"))
    assert {p.stem for p in (root/"probes").iterdir()} == set(hashes)
    timeline = {"registered": utc(stamps["registration.json"]), "sealed": utc(stamps["seal.json"])}
    checks = check_logs(root, rows, g, timeline)
    return dict(timing=timeline, counts=checks, models=len(hashes), steps=dict(steps),
                total_epochs=sum(t["epochs"] for t in rows.values()), seal=digest(root/"seal.json"),
                model_manifest=value_hash(hashes))


def check_logs(root, rows, g, timeline):
    start, verified, done, skipped = (Counter() for _ in range(4))
    queue = [f"plus-snorm-s{i}-T8" for i in range(801, 806)]
    queue += [f"plus-anorm-s{i}-T0" for i in range(801, 806)]
    times, jobs = defaultdict(list), {}
    alarms, scripts, batches, embedded = [], {}, {}, {}
    logs = root/"logs"
    for batch in sorted(logs.glob("g4*")):
        scripts[batch.name] = digest(batch/"batch.sh")
        if g:
            embedded[batch.name] = launcher(batch/"batch.sh")
        exit_code = int((batch/"exit").read_text())
        assert exit_code == int(batch.name == "g4f_main0")
        timeline[batch.name+"_exit"] = utc((batch/"exit").stat().st_mtime_ns)
        count = 0
        for file in sorted(batch.glob("*.log")):
            if file.name == "batch.log":
                continue
            if g:
                assert file.with_suffix(".status").read_text().strip() == "0"
                assert sum(line.startswith("start ") for line in file.read_text().splitlines()) == 1
            for line in file.read_text().splitlines():
                if line.startswith("start "):
                    _, key, after, n, label = line.split()
                    assert (after, n, label) == ("after", "0", "epochs") and key in rows
                    if g:
                        i = queue.index(key)
                        assert file.name == f"job-{i}.log"
                        assert batch.name == ("g4g_first" if i < 8 else "g4g_last")
                        assert rows[key]["card"] == 1
                    assert key not in jobs
                    jobs[key] = file
                    start[key] += 1
                    count += 1
                elif line.startswith("progress "):
                    _, key, e, duration = line.split()
                    assert jobs[key] == file and done[key] == 0 and int(e) == len(times[key])+1
                    times[key].append(float(duration))
                elif line.startswith("complete "):
                    _, key, epochs, label = line.split()
                    assert jobs[key] == file and label == "epochs"
                    assert len(times[key]) == int(epochs) == rows[key]["epochs"]
                    done[key] += 1
                elif line.startswith("complete, skipped "):
                    skipped[line.split()[-1]] += 1
                elif line.startswith("verified "):
                    key = line.split()[-1]
                    if g:
                        assert done[key] == 1 and file.name == f"job-{queue.index(key)}.log"
                    verified[key] += 1
                elif line.startswith(("Traceback", "Error:", "Killed")):
                    alarms.append((batch.name, file.name))
        batches[batch.name] = count
    fail = "gin-spost-s801-T8"
    early = [f"plus-grid-s{i}-T0" for i in range(802, 806)]
    assert start == done == Counter(rows.keys())
    assert skipped == Counter([] if g else early)
    assert verified == (start if g else (start - Counter([fail]) + Counter(early)))
    assert alarms == ([] if g else [("g4f_main0", "snn-0.log")])
    assert len(scripts) == (2 if g else 5)
    if g:
        assert scripts == WAVES and batches == dict(g4g_first=8, g4g_last=2)
        for wave in ("first", "last"):
            folder = logs/("g4g_"+wave)
            assert (folder/"batch.log").read_text().splitlines().count(f"done {wave} failures=0") == 1
            assert len(list(folder.glob("*.status"))) == batches[folder.name]
        first_exit = [(logs/"g4g_first"/f"job-{i}.status").stat().st_mtime_ns for i in range(8)]
        last_start = min(rows[k]["windows"][0][1] for k in queue[8:])
        timeline["last_start"] = utc(last_start)
        timeline["exited_at_last_start"] = sum(v < last_start for v in first_exit)
        assert timeline["exited_at_last_start"] >= 2
    else:
        assert scripts == read(root/"seal.json")["progress"]["scripts"]
    for key, row in rows.items():
        for x, t in zip(row["history"], times[key], strict=True):
            assert round(x["train_seconds"]+x["val_seconds"], 3) == t, (key, x["epoch"])
    return dict(starts=sum(start.values()), completions=sum(done.values()), epoch_lines=sum(map(len, times.values())),
                verified=len(verified), skipped=sum(skipped.values()), alarms=alarms, script_hashes=scripts,
                starts_per_batch=batches, embedded=embedded)


if __name__ == "__main__":
    # 通过 stdin 运行时，调用端用同一份字节编译、执行并计算指纹。
    source = globals().get("audit_source")
    if source is None:
        source = Path(__file__).read_bytes()
    folder = Path(os.environ["OUT"])
    result = verify_server(folder, folder.parent/"gnntosnn-04e-paired")
    result["auditor_lf_sha256"] = sha256(source.replace(b"\r\n", b"\n")).hexdigest()
    print(json.dumps(result, sort_keys=True, allow_nan=False))
