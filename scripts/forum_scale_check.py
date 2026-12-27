"""05a 只使用合成不平衡输入，比对大树分箱、内存、文本重载和原参数梯度。"""
import argparse
import json
import os
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
from scipy.special import expit

from forum_archive import require
from forum_hardware_check import synthetic
from forum_fit import one_fit, boosted_input, logistic
from forum_features import scaler
from forum_specs import CPU_THREADS, Trial
from forum_metrics import auc, threshold


def data(n, seed):
    d = synthetic(n, seed)
    x = d["full"]
    x[:, -1] = 1.
    x[:, -2] = x[:, 0]
    x[:, -3] = x[:, 0]*2.
    raw = x[:, (1, 3, 4, 12, 24, 47, 152, 157, 186, 231, 285)].astype(float)
    norm = (raw-raw.mean(0))/np.maximum(raw.std(0), 1.e-7)
    p = expit(-2.6+.34*norm.sum(1))
    d["y"] = (np.random.default_rng(seed+1).random(n) < p).astype(np.uint8)
    require(.04 < d["y"].mean() < .17 and x.shape == (n, 293), "合成类别或规模异常")
    return d


def fixed(train):
    scale = scaler(train)
    for c in [1.e-4, .001, .01, .1, 1., 10., 100., 1000.]:
        tick = time.monotonic()
        w, record = logistic(train, scale, c)
        x = (train["full"].astype(float)-scale["full_mu"])/scale["full_sd"]
        error = expit(x@w[:-1]+w[-1])-train["y"]
        maximum = float(np.max(abs(np.r_[error@x+w[:-1]/c, error.sum()])))/len(x)
        require(abs(maximum-record["gradient"]) < 1.e-10 and maximum <= 1.e-5, "原始坐标复算不符")
        print(json.dumps(dict(family="logit", c=c, original_gradient=maximum, **record,
                              time_s=time.monotonic()-tick)), flush=True)


def tree(train, val, name, out):
    idx = 5101
    trial = Trial(name, 38, idx)
    params = dict(objective="binary", metric="auc", num_threads=CPU_THREADS, deterministic=True,
                  force_col_wise=True, verbosity=-1, seed=idx, bagging_seed=idx,
                  feature_fraction_seed=idx, data_random_seed=idx, bagging_fraction=.85,
                  bagging_freq=1, feature_fraction=.85, feature_pre_filter=False, **trial.config)
    x, y = boosted_input(train, name), train["y"]
    v, truth = boosted_input(val, name), val["y"]
    # 这组故意不启用早停，以核对最大树数。keep_training_booster 保留原始内存对象。
    a = lgb.Dataset(x, y)
    b = lgb.Dataset(v, truth, reference=a)
    curve = {}
    tick = time.monotonic()
    model = lgb.train(params, a, num_boost_round=450, valid_sets=[b], valid_names=["v"],
                      keep_training_booster=True, callbacks=[lgb.record_evaluation(curve)])
    require(model.current_iteration() == 450 and params["num_leaves"] == 127, "未达指定压力")
    for j in sorted({1, 40, 200, 450, 1+int(np.argmax(curve["v"]["auc"]))}):
        p = model.predict(v, num_iteration=j, num_threads=CPU_THREADS)
        path = out/(name+str(j)+".txt")
        with path.open("x", encoding="utf8") as fp:
            fp.write(model.model_to_string(num_iteration=j))
        def loaded():
            booster = lgb.Booster(model_file=str(path))
            return booster.predict(v, num_threads=CPU_THREADS)
        q, r = loaded(), loaded()
        raw = float(curve["v"]["auc"][j-1])
        info = dict(family=name, leaves=127, it=j, changed=int(np.sum(p != q)),
                    drift=float(np.max(abs(p-q))), reload_changed=int(np.sum(q != r)),
                    auc_memory_delta=auc(truth, p)-raw, auc_reload_delta=auc(truth, q)-raw,
                    threshold_changed=threshold(truth, p, "balanced") != threshold(truth, q, "balanced"))
        print(json.dumps(info, sort_keys=True), flush=True)
        require(info["changed"] == info["reload_changed"] == 0 and abs(info["auc_reload_delta"]) <= 1.e-10
                and not info["threshold_changed"], "内存、文本重载或指标发生差异")
    # 用正式函数再测一次含早停、保存与严格回读的完整路径。
    early = one_fit(Trial(name, 39, 5102), train, val, scaler(train), "balanced", out/"official", "cpu")
    require(early["reload_exact"] and (len(early["epochs"]) == 450
            or len(early["epochs"])-early["chosen"] == 40), "正式早停条件不符")
    print(json.dumps(dict(family=name, official_steps=len(early["epochs"]), best=early["chosen"],
                          exact=early["reload_exact"], seconds=time.monotonic()-tick)), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("family", choices=("logit", "time", "full"))
    ap.add_argument("tag")
    opt = ap.parse_args()
    require(opt.tag.isalnum() and not os.environ.get("CUDA_VISIBLE_DEVICES"), "仅合成 CPU")
    dest = Path(os.environ["TMPDIR"])/("toy-imbalance-"+opt.tag+"-"+opt.family)
    dest.mkdir(mode=0o700)
    tr = data(100000, 10001)
    print(json.dumps(dict(family=opt.family, n_train=len(tr["y"]), rate=float(tr["y"].mean()))))
    if opt.family == "logit":
        fixed(tr)
    else:
        va = data(87552, 14937)
        print(json.dumps(dict(family=opt.family, n_val=len(va["y"]), rate=float(va["y"].mean()))))
        tree(tr, va, opt.family, dest)
