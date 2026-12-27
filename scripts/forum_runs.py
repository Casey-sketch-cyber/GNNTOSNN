"""05a 训练与复核。进程只见训练包的显式文件名，无需访问源区。"""
from collections import defaultdict
import importlib.metadata
import math
import os
import sys
import time

import numpy as np
import scipy
import torch

from forum_archive import read, require, save, sha
from forum_fit import one_fit, predict
from forum_metrics import ORDER, FIXED, auc, threshold
from forum_nets import NEURAL
from forum_specs import (GRID, EPOCHS, PATIENCE, BOOST, BOOST_WAIT, TREE, array_hash,
                         choose, digest, load_train, trials, unpack, check_tensor)


def versions():
    return dict(python=list(sys.version_info[:3]), torch=str(torch.__version__),
                numpy=np.__version__, scipy=scipy.__version__, cuda=torch.version.cuda,
                lightgbm=importlib.metadata.version("lightgbm"))


def trial_files(root, t):
    folder = root/"models"/t.key
    return folder, folder/t.filename, folder/"validation.npy", folder/"record.json"


def check_quiet(root):
    require(not (root/"halt").exists(), "出现异常，整批停核")


def authorize_fit(root, step):
    """训练阶段每个入口都拒绝进入选择之后的旧阶段和任何解封残留。"""
    check_quiet(root)
    forbidden = ("input-opened.json", "input.npz", "released.json", "infer-start.json", "infer-done.json",
                 "sealed.json", "label-opened.json", "weekly.json", "results.json", "frozen.json")
    if step in ("screen", "select"):
        forbidden += ("chosen.json", "confirm-start.json", "confirm-done.json")
        require(not any((root/"events").glob("confirm-*")), "发现确认记录")
    else:
        require(step in ("confirm", "freeze") and (root/"chosen.json").is_file(), "缺少选择表")
    require(not any(os.path.lexists(root/name) for name in forbidden)
            and not any((root/"outputs").iterdir()) and not any((root/"events").glob("infer-*")),
            "存在解封或后续阶段记录")


def stopping(scores, chosen, limit, wait):
    """独立推导唯一合法停止点与首次最高轮。训练过程不调用。"""
    require(1 <= len(scores) <= limit and all(0. <= v <= 1. for v in scores), "轮数或分数错误")
    best = 0
    expected = limit
    for i, value in enumerate(scores):
        if value > scores[best]:
            best = i
        if i-best == wait:
            expected = i+1
            break
    require(chosen == best+1 and len(scores) == expected, "最优轮或早停不符")


def expected_tree(t):
    """只供独立审核，逐项固定，调用训练代码可能让同一处错误通过两次。"""
    return dict(objective="binary", metric="auc", num_threads=4, deterministic=True,
                force_col_wise=True, verbosity=-1, seed=t.seed, data_random_seed=t.seed,
                bagging_seed=t.seed, feature_fraction_seed=t.seed, bagging_fraction=.85,
                feature_fraction=.85, bagging_freq=1, feature_pre_filter=False, **t.config)


def check_owner():
    parent = os.environ.get("FORUM_OWNER")
    if parent is not None:
        require(int(parent) == os.getppid() and os.getppid() > 1, "主控进程变化")


def get_reg(root, commit):
    check_quiet(root)
    reg = read(root/"registered.json")
    require(reg["commit"] == commit and reg["versions"] == versions() and
            reg["grid"] == digest(GRID), "当前版本或环境与执行登记不符")
    return reg


def manifest_stage(root, step):
    if step == "screen":
        return trials(), sha(root/"registered.json")
    selection = read(root/"chosen.json")
    require(selection["registration"] == sha(root/"registered.json"), "选择表来源变化")
    selected = trials(selection["models"])
    if step == "confirm":
        return [t for t in selected if t.model not in FIXED], sha(root/"chosen.json")
    require(step == "infer", "未知阶段")
    require(read(root/"frozen.json")["choice"] == sha(root/"chosen.json"), "冻结表来源变化")
    released = read(root/"released.json")
    require(released["freeze"] == sha(root/"frozen.json"), "开放输入前未完成冻结")
    return selected, sha(root/"released.json")


def expected_lanes(todo):
    return sorted(set(t.lane for t in todo))


def phase_lanes(step):
    """不读取源区。确认不重拟合确定性对照。"""
    if step == "screen":
        return expected_lanes(trials())
    todo = trials({k: {"index": 0} for k in ORDER})
    return expected_lanes([t for t in todo if step == "infer" or t.model not in FIXED])


def lane_device(lane):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    if not lane.startswith("net"):
        require(visible == "" and torch.cuda.device_count() == 0, "CPU 进程不得使用显卡")
        return "cpu", {}
    card = int(lane[3])
    require(visible and "," not in visible and torch.cuda.device_count() == 1
            and os.getenv("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "显卡范围或确定性配置异常")
    gpu = torch.cuda.get_device_properties(0)
    require("RTX 6000D" in gpu.name and str(gpu.uuid).removeprefix("GPU-").lower() ==
            os.environ["FORUM_CARD_UUID"].removeprefix("GPU-").lower() and int(os.environ["FORUM_CARD"]) == card,
            "显卡型号或分配不符")
    return "cuda:0", dict(card=card, name=gpu.name, memory=gpu.total_memory,
                          uuid_hash=digest(str(gpu.uuid).removeprefix("GPU-").lower()))


def locked_load(root, reg, t, normal, x, device):
    """只在全名单确认后运行。每个模型独占一次预测入口，不读取标签。"""
    frozen = read(root/"frozen.json")
    folder, weights, _, rec = trial_files(root, t)
    info = read(rec)
    require(frozen["registration"] == sha(root/"registered.json") and
            frozen["entries"][t.key] == sha(rec) and sha(weights) == info["weights"]
            and info["registration"] == digest(reg), "拟预测模型与冻结记录不一致")
    dest = root/"outputs"/t.key
    dest.mkdir(mode=0o700)
    start = time.time_ns()
    save(dest/"opened.json", dict(key=t.key, start=start, release=sha(root/"released.json")))
    p = predict(t, normal, weights, x, device)
    with (dest/"prob.npy").open("xb") as file:
        np.save(file, p, allow_pickle=False)
    check_quiet(root)
    return dict(key=t.key, start_ns=start, end_ns=time.time_ns(), n=len(p),
                weights=info["weights"], threshold=info["threshold"], opened=sha(dest/"opened.json"),
                probabilities=sha(dest/"prob.npy"), fitted=sha(rec))


def run_lane(root, commit, step, lane):
    reg = get_reg(root, commit)
    tasks, dependency = manifest_stage(root, step)
    work = [t for t in tasks if t.lane == lane]
    require(work and lane in phase_lanes(step), "空通道")
    log = root/"events"/(step+"-"+lane)
    log.mkdir(mode=0o700)
    device, hardware = lane_device(lane)
    if lane.startswith("net"):
        require(hardware["uuid_hash"] == reg["cards"][lane[3]], "设备与登记不一致")
    stamp = dict(stage=step, lane=lane, hardware=hardware, commit=commit,
                 dependency=dependency, registration=digest(reg))
    save(log/"start.json", dict(**stamp, started=time.time_ns(), work=[t.key for t in work]))
    if step != "infer":
        authorize_fit(root, step)
        train, val, normal, primary = load_train(root/"training", reg["source"])
    else:
        release = read(root/"released.json")
        normal = unpack(root/"training/stats.npz", reg["stats"])
        x = unpack(root/"input.npz", release["input"])
        check_tensor(x, release["n"], False)
    log_files = {}
    for t in work:
        check_owner()
        check_quiet(root)
        if step == "infer":
            doc = locked_load(root, reg, t, normal, x, device)
            file = root/"outputs"/t.key/"record.json"
        else:
            folder, _, _, file = trial_files(root, t)
            doc = one_fit(t, train, val, normal, primary, folder, device)
        check_quiet(root)
        save(file, dict(**stamp, **doc))
        log_files[t.key] = sha(file)
        print(step, lane, "completed", t.key, len(log_files), "of", len(work), flush=True)
    check_owner()
    require(dependency == manifest_stage(root, step)[1], "阶段依赖中途变化")
    save(log/"done.json", dict(**stamp, ended=time.time_ns(), start=sha(log/"start.json"),
                              files=log_files))


def audit_lanes(root, step, reg):
    check_quiet(root)
    tasks, dependency = manifest_stage(root, step)
    files = {}
    prior = {"screen": "registered", "confirm": "chosen", "infer": "released"}[step]
    floor = read(root/(prior+".json"))["time_ns"]
    current = read(root/"registered.json")
    require(current == reg, "登记已改变")
    expected = set(phase_lanes(step))
    actual = {p.name.split("-", 1)[1] for p in (root/"events").glob(step+"-*")}
    require(actual == expected, "训练进程或记录缺失")
    for lane in sorted(expected):
        folder = root/"events"/(step+"-"+lane)
        opened, closed = read(folder/"start.json"), read(folder/"done.json")
        keys = [t.key for t in tasks if t.lane == lane]
        require(opened["work"] == keys and closed["start"] == sha(folder/"start.json")
                and set(closed["files"]) == set(keys) and floor < opened["started"] < closed["ended"],
                "进程清单或时间序冲突")
        if lane.startswith("net"):
            require(opened["hardware"]["card"] == int(lane[3]) and
                    opened["hardware"]["uuid_hash"] == reg["cards"][lane[3]], "物理卡不符")
        stamp = dict(stage=step, lane=lane, hardware=opened["hardware"], commit=reg["commit"],
                     dependency=dependency, registration=digest(reg))
        end = opened["started"]
        for key in keys:
            f = root/("outputs" if step == "infer" else "models")/key/"record.json"
            doc = read(f)
            require(all(opened[k] == closed[k] == doc[k] == v for k, v in stamp.items())
                    and doc["key"] == key and sha(f) == closed["files"][key] and
                    end <= doc["start_ns"] < doc["end_ns"] <= closed["ended"], "记录或时序异常")
            files[key] = sha(f)
            end = doc["end_ns"]
    return files


def audit_fits(root, reg, include_confirm):
    """只用 V 和已登记轨迹重算选型，不触发推理。"""
    files = audit_lanes(root, "screen", reg)
    candidates = trials()
    if include_confirm:
        files.update(audit_lanes(root, "confirm", reg))
        candidates += manifest_stage(root, "confirm")[0]
    require(set(files) == {t.key for t in candidates} == {d.name for d in (root/"models").iterdir()},
            "任务集合变化")
    _, val, _, primary = load_train(root/"training", reg["source"])
    streams, inits, rows = {}, {}, {}
    for t in candidates:
        folder, weights, vfile, report = trial_files(root, t)
        row = read(report)
        rows[t.key] = row
        require(row["key"] == t.key and row["seed"] == t.seed and row["model"] == t.model
                and row["config"] == t.config and row["candidate"] == t.candidate
                and row["lane"] == t.lane and row["reload_exact"] and row["weights"] == sha(weights)
                and row["val_file"] == sha(vfile) and row["start_ns"] < row["trained_ns"] < row["end_ns"],
                "训练来源错误")
        p = np.load(vfile, allow_pickle=False)
        require(array_hash(p) == row["val_prediction"] and row["val_auc"] == auc(val["y"], p)
                and row["threshold"] == threshold(val["y"], p, primary, t.model == "constant"),
                "重算验证概率、排序指标或阈值不符")
        hist = row["epochs"]
        scores = [r["val_auc"] for r in hist]
        require([h["epoch"] for h in hist] == list(range(1, len(hist)+1)) and
                all(0. <= x <= 1. for x in scores) and 1+int(np.argmax(scores)) == row["chosen"]
                and math.isclose(max(scores), row["val_auc"], rel_tol=0., abs_tol=1.e-10), "未选首次最高轮")
        if t.model in NEURAL:
            limit, wait = EPOCHS, PATIENCE
            tag = ("gin" if t.model == "ginmean" else t.model, t.seed)
            require(inits.setdefault(tag, row["initial"]) == row["initial"], "同编号初值不一致")
            for h in hist:
                require(math.isfinite(h["train_loss"]) and math.isfinite(h["max_grad"]) and
                        streams.setdefault((t.seed, h["epoch"]), h["shuffle"]) == h["shuffle"], "打乱流不符")
        elif t.model in TREE:
            limit, wait = BOOST, BOOST_WAIT
            require(row["params"] == expected_tree(t), "树参数与拟合清单不符")
        else:
            require(len(hist) == 1 and t.seed == 0, "固定模型重复训练")
            continue
        stopping(scores, row["chosen"], limit, wait)
    return files, rows, choose({t.key: rows[t.key] for t in trials()})


def select(root, commit):
    authorize_fit(root, "select")
    reg = get_reg(root, commit)
    entries, _, selected = audit_fits(root, reg, False)
    save(root/"chosen.json", dict(commit=commit, registration=sha(root/"registered.json"),
                                  models=selected, entries=entries, time_ns=time.time_ns()))


def freeze(root, commit):
    authorize_fit(root, "freeze")
    reg = get_reg(root, commit)
    files, _, choice = audit_fits(root, reg, True)
    prior = read(root/"chosen.json")
    require(prior["models"] == choice and len(files) == 401 and
            prior["entries"] == {t.key: files[t.key] for t in trials()}, "选型或记录改变")
    selected = trials(choice)
    require(len(selected) == 90 and not (root/"input.npz").exists(), "预测清单或盲态不符")
    save(root/"frozen.json", dict(commit=commit, registration=sha(root/"registered.json"),
                                  choice=sha(root/"chosen.json"), files=files,
                                  entries={t.key: files[t.key] for t in selected}, time_ns=time.time_ns()))


def audit_predictions(root, reg):
    files = audit_lanes(root, "infer", reg)
    tasks, _ = manifest_stage(root, "infer")
    frozen = read(root/"frozen.json")
    released = read(root/"released.json")
    require(set(files) == set(frozen["entries"]) == {d.name for d in (root/"outputs").iterdir()} and
            len(files) == 90 and sha(root/"input.npz") == released["input"], "输入或预测数量改变")
    by_model = defaultdict(list)
    for t in tasks:
        dest = root/"outputs"/t.key
        rec = read(dest/"record.json")
        opened = read(dest/"opened.json")
        _, weights, _, source = trial_files(root, t)
        fit = read(source)
        require(rec["opened"] == sha(dest/"opened.json") and rec["start_ns"] == opened["start"]
                and opened["key"] == t.key and opened["release"] == sha(root/"released.json")
                and rec["fitted"] == sha(source) == frozen["entries"][t.key]
                and rec["weights"] == fit["weights"] == sha(weights)
                and fit["threshold"] == rec["threshold"] and rec["n"] == released["n"]
                and rec["probabilities"] == sha(dest/"prob.npy"), "冻结样本预测证据不符")
        p = np.load(dest/"prob.npy", allow_pickle=False)
        require(p.shape == (released["n"],) and p.dtype == np.float64 and
                np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)), "预测数组错误")
        by_model[t.model].append((p, rec["threshold"]))
    require(set(by_model) == set(ORDER), "模型缺失")
    return files, dict(by_model)


def seal_predictions(root, commit):
    reg = get_reg(root, commit)
    files, _ = audit_predictions(root, reg)
    save(root/"sealed.json", dict(commit=commit, release=sha(root/"released.json"),
                                  entries=files, time_ns=time.time_ns()))
