"""B 封存演练。只使用空白临时目录及自造图，不调用实图准入入口。"""
import os
import subprocess
import sys
import tempfile
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from countgin.base import (check, digest, load_json, need, record, save_pack)
from countgin.features import kernel_library
from countgin.graphs import library
from countgin.isolation import metadata, release
from . import access, audit, blind, check_fit, pair, race, recipes, statistics_b
from .gate import DATA, bound, environment, official, root


def refused(test):
    try:
        test()
    except (ValueError, FileExistsError):
        return
    raise ValueError("本应被拦截")


def prepare(place, key):
    dll = library(place)
    lib = kernel_library(place)
    t, v, h = check_fit.data(dll, DATA[key][2])
    f = place/"organize"/key
    f.mkdir(parents=True)
    files = {r+"0.npz": save_pack(f/(r+"0.npz"), p, sealed=r == "H")
             for r, p in zip("TVH", (t, v, h), strict=True)}
    y = dict(y=np.arange(40, dtype=np.int64) % DATA[key][2],
             group=np.r_[np.arange(34), 0, 0, 0, 3, 5, 5],
             h_sha=np.frombuffer(bytes.fromhex(files["H0.npz"]), dtype=np.uint8))
    files["Y0.npz"] = save_pack(f/"Y0.npz", y, sealed=True)
    return record(place/"mock.json", dict(files=files, split=dict(fold_n=[40, 40]),
                                          kernel=digest(lib), synthetic=True))


class Tiny:
    """仅在核对演练记录时使用，真实轨迹核对另测。"""
    def __init__(self, name, i):
        self.raw = recipes.recipe(name, i)
        self.updates, self.limit = 2, 2

    def __getattr__(self, k):
        return getattr(self.raw, k)

    def stop(self, e, chosen):
        return e == 2


def train(place, raw, key, sha, lib):
    chosen = {}
    for m in (*recipes.NETS, "cpu"):
        unit = f"{key}-0-{m}"
        data = race.work(sha, unit, raw, place/unit, place/"STOP", torch.device("cpu"),
                         short=2, lib=lib)
        result = data["result"]
        if m != "cpu":
            # 原封不动的实图核对必须拒绝合成短程。
            refused(lambda: audit.verify_neural(result, m, 160, 40, place/unit))
            with patch.object(audit, "recipe", Tiny):
                selected = audit.verify_neural(result, m, 160, 40, place/unit)
                bad = deepcopy(result)
                bad["rows"][-1]["seed"] = recipes.SCREEN
                refused(lambda: audit.verify_neural(bad, m, 160, 40, place/unit))
        else:
            selected = audit.verify_classic(result, 160, 40, place/unit)
            bad = deepcopy(result)
            bad["tree"]["rows"][0]["history"][-1][0] = 41
            refused(lambda: audit.verify_classic(bad, 160, 40, place/unit))
        chosen.update(selected)
    need(set(chosen) == set(recipes.ALL), "名次表")
    return dict(fold=0, n=40, nt=160, nv=40, selected=chosen,
                majority=int(np.bincount(raw["T"]["y"]).max()))


def subtask(directory, key, role, manifest):
    p = Path(directory)
    need(p.resolve() == p and p.parent == root()/"tmp" and p.name.startswith("chain-")
         and key in DATA and role in ("fit", "cpu", "net", "score"), "仅演练")
    info = load_json(p/"mock.json", manifest)
    need(info["synthetic"] is True, "禁止真实模式")
    sha = bound()
    f = p/"organize"/key
    kernel = check(p/"kernel05b.so", info["kernel"])
    record(p/(role+".claim"), dict(worker=role))
    refused(lambda: record(p/(role+".claim"), {}))
    raw, checks, opened = access.read_role(p, info, 240, role, key, 0)
    forbidden = "T" if role in ("net", "score") else "Y"
    refused(lambda: digest(f/(forbidden+"0.npz")))
    refused(lambda: digest(f/"T1.npz"))
    if role == "fit":
        summary = train(p, raw, key, sha, kernel)
    else:
        fold = load_json(p/"fit.json")
        stem = f"{key}-0-"
        if role == "score":
            hashes = {stem+r: load_json(p/(r+".json"))["packet"] for r in ("net", "cpu")}
            pred = blind.predictions(p, key, 0, hashes, fold)
            refused(lambda: blind.predictions(p, key, 0, {k: "0"*64 for k in hashes}, fold))
            wrong = dict(pred, gin=pred["gin"][:2])
            refused(lambda: statistics_b.validate(wrong, 40, DATA[key][2]))
            y = raw["Y"]
            counts = statistics_b.grouped(y["y"], y["group"], pred, DATA[key][2])
            pair.verify(counts, 40, DATA[key][2], 34)
            refused(lambda: pair.verify(counts, 40, DATA[key][2], 35))
            summary = dict(checked=True)
        else:
            if role == "net":
                cls, _ = official()
                pred = blind.neural(cls, key, stem, p, sha, fold, raw["H"], torch.device("cpu"))
            else:
                pred = blind.cpu(kernel, key, stem, p, fold, raw["T"], raw["H"])
            summary = dict(packet=save_pack(p/(stem+role+".npz"), pred))
    need(opened == set(checks), "角色访问")
    dest = p/(role+".json")
    code = record(dest, summary)
    dest.chmod(0o400)
    print("sealed", role, code, flush=True)


def execute(key):
    p = Path(tempfile.mkdtemp(prefix="chain-", dir=root()/"tmp"))
    manifest = prepare(p, key)
    f = p/"organize"/key
    h, y = f/"H0.npz", f/"Y0.npz"
    state = {j: metadata(j) for j in (h, y)}

    def invoke(role):
        cmd = [sys.executable, "-B", "-m", "authorgin.check_chain", str(p), key, role, manifest]
        with (p/(role+".log")).open("xb") as fp:
            subprocess.run(cmd, stdout=fp, stderr=subprocess.STDOUT, check=True)
        return access.frozen_log(p, role)[0]

    fold = invoke("fit")
    need(all(metadata(j) == state[j] for j in state), "演练越界")
    release([h], True)
    try:
        invoke("cpu")
        invoke("net")
    finally:
        release([h], False)
    need(metadata(y) == state[y], "提前开标签")
    release([y], True)
    try:
        need(invoke("score")["checked"], "计分演练失败")
    finally:
        release([y], False)
    need(metadata(h)[-1] == metadata(y)[-1] == 0, "没有重封")
    different = fold["selected"]["gin"] != fold["selected"]["original"]
    return dict(key=key, methods=len(fold["selected"]), different=different, roles=4,
                predictions=28, rejected_short=True, access_control=True, resealed=True)


def checks():
    # 完整日程的验证轨迹，独立造出在 120、36、350、300 轮停止的四种例子。
    for cell, epochs, improve in [(0, 120, False), (5, 36, False), (2, 350, True), (6, 300, True)]:
        cfg = recipes.recipe("gin", cell)
        log = []
        for i in range(epochs):
            power = i//50 if cell < 4 else 0 if improve else max(0, i-1)//12
            log.append([1+i if improve else 1, 1., cfg.rate*(.5**power)])
        row = dict(method="gin", cell=cell, epochs=epochs, history=log, loss=1.,
                   best=epochs if improve else 1, hits=epochs if improve else 1, capped=improve,
                   steps=(50 if cell < 4 else 32)*epochs, parameters=1)
        audit.trajectory(row, 500, True)
        refused(lambda: audit.trajectory(dict(row, best=2), 500, True))
        refused(lambda: audit.trajectory(dict(row, capped=not improve), 500, True))
    test = dict(trials=30, limited=[])
    diag = {m: test for m in recipes.ALL}
    y, g = np.arange(80) % 2, np.arange(80)
    n = [dict(n=80, nt=600)]*9 + [dict(n=80, nt=400)]
    cases = {}
    for title in ("stable", "tie", "unresolved", "behind"):
        folds = []
        for f in range(10):
            values = {}
            for m in recipes.ALL:
                pred = np.tile(y, (1 if m in recipes.CLASSIC else 3, 1)).astype(np.int16)
                if m != "gin":
                    pred[:, :4] ^= 1
                elif title == "tie":
                    pred[:, :4] ^= 1
                elif title == "unresolved" and f < 4:
                    pred[:, :8] ^= 1
                elif title == "behind":
                    pred[:, :10] ^= 1
                values[m] = pred
            folds.append(statistics_b.grouped(y, g, values, 2))
        table = statistics_b.evaluate(folds, n, diag)
        need(table["status"] == title and table["ratio_max"] == .2, "胜负分支")
        if title == "stable":
            need(table["paired"]["tree"]["accuracy"]["low"] == 5., "折差")
            weak = dict(diag, gcn=dict(test, limited=["training"]))
            need(statistics_b.evaluate(folds, n, weak)["status"] == "unresolved", "受限分支")
        cases[title] = True
    return cases


if __name__ == "__main__":
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "" and root().parent.name == "rank", "CPU")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if len(sys.argv) == 1:
        ver, env = bound(), environment()
        cases = checks()
        done = [execute(k) for k in DATA]
        print(record(root()/"reports"/("chain-"+ver[:10]+".json"),
                     dict(commit=ver, synthetic=True, environment=env, cases=cases, checks=done)))
    else:
        subtask(*sys.argv[1:])
