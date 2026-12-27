"""05a 单个候选的完整训练。只接受显式的训练、验证张量与 T 统计量。"""
import copy
import hashlib
import math
import random
import time

import numpy as np
import torch
from scipy.optimize import minimize
from scipy.linalg import solve_triangular
from scipy.special import expit
from torch.nn import functional as F

from forum_archive import require, sha
from forum_features import TIME_WIDTH
from forum_metrics import auc, threshold
from forum_nets import Classifier, NEURAL, adjacency
from forum_specs import (BATCH, BOOST, BOOST_WAIT, CPU_THREADS, EPOCHS, PATIENCE,
                         TREE, array_hash)


def reproducible(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.mha.set_fastpath_enabled(False)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)


def normed(data, normal, name):
    return (data[name]-normal[name+"_mu"])/normal[name+"_sd"]


def device_inputs(data, normal, name, device):
    x = torch.as_tensor(normed(data, normal, "node").astype(np.float32), device=device)
    a = adjacency(torch.as_tensor(data["parent"], device=device), name)
    return x, a


def network(job, normal):
    return Classifier(job.model, job.config["dropout"], float(normal["degree_log"][0]))


def initial(model):
    sample = hashlib.sha256()
    for k, v in model.named_parameters():
        sample.update(k.encode("utf8")+b"\x00")
        sample.update(v.detach().numpy().tobytes())
    return sample.hexdigest()


@torch.inference_mode()
def probabilities(net, x, a):
    net.eval()
    out = []
    for first in range(0, len(x), BATCH):
        b = slice(first, first+BATCH)
        out.append(net(x[b], None if a is None else a[b]))
    logits = torch.cat(out).cpu().numpy().astype(np.float64)
    require(np.isfinite(logits).all(), "预测出现非有限值")
    return expit(logits)


def train_net(job, train, val, normal, weights, device):
    reproducible(job.seed)
    model = network(job, normal)
    key = initial(model)
    nparams = sum(p.numel() for p in model.parameters())
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=job.config["lr"], weight_decay=1.e-4)
    rng = np.random.Generator(np.random.PCG64(job.seed))
    x, a = device_inputs(train, normal, job.model, device)
    vx, va = device_inputs(val, normal, job.model, device)
    y = torch.as_tensor(train["y"], device=device, dtype=torch.float32)
    records = []
    best, epoch = -1., 0
    for step in range(1, EPOCHS+1):
        order = rng.permutation(len(y))
        stream = array_hash(order)
        perm = torch.as_tensor(order, device=device)
        model.train()
        total = torch.zeros((), device=device, dtype=torch.float64)
        max_norm = total
        for ids in perm.split(BATCH):
            optimizer.zero_grad(set_to_none=True)
            pred = model(x[ids], None if a is None else a[ids])
            loss = F.binary_cross_entropy_with_logits(pred, y[ids])
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            max_norm = torch.maximum(max_norm, norm.detach())
            total = total + loss.detach()*len(ids)
            optimizer.step()
        loss_value = total.item()/len(y)
        peak = max_norm.item()
        require(math.isfinite(loss_value) and math.isfinite(peak), "损失或梯度异常")
        p = probabilities(model, vx, va)
        value = auc(val["y"], p)
        records.append(dict(epoch=step, val_auc=value, train_loss=loss_value,
                            max_grad=peak, shuffle=stream))
        if value > best:
            best, epoch = value, step
            saved = copy.deepcopy(model.state_dict())
            picked = p
        if step-epoch >= PATIENCE:
            break
    with weights.open("xb") as f:
        torch.save({k: v.cpu() for k, v in saved.items()}, f)
    return picked, dict(initial=key, epochs=records, chosen=epoch, parameters=nparams)


def boosted_input(x, model):
    return x["full"] if model == "full" else np.ascontiguousarray(x["full"][:, :TIME_WIDTH])


def train_tree(job, train, val, weights):
    import lightgbm as lgb
    seed = job.seed
    params = dict(objective="binary", metric="auc", num_threads=CPU_THREADS,
                  deterministic=True, force_col_wise=True, verbosity=-1,
                  seed=seed, bagging_seed=seed, feature_fraction_seed=seed,
                  data_random_seed=seed, bagging_fraction=.85, bagging_freq=1,
                  feature_fraction=.85, feature_pre_filter=False, **job.config)
    a = lgb.Dataset(boosted_input(train, job.model), train["y"])
    vx = boosted_input(val, job.model)
    b = lgb.Dataset(vx, val["y"], reference=a)
    curves = {}
    model = lgb.train(params, a, num_boost_round=BOOST, valid_sets=[b], valid_names=["v"],
                      callbacks=[lgb.record_evaluation(curves),
                                 lgb.early_stopping(BOOST_WAIT, first_metric_only=True, verbose=False)])
    tick = int(model.best_iteration)
    records = [dict(epoch=i, val_auc=float(v)) for i, v in enumerate(curves["v"]["auc"], 1)]
    require(tick == 1+int(np.argmax(curves["v"]["auc"])), "树模型未选择首次最佳轮")
    p = model.predict(vx, num_iteration=tick, num_threads=CPU_THREADS)
    require(math.isclose(auc(val["y"], p), records[tick-1]["val_auc"], rel_tol=0., abs_tol=1.e-10),
            "树排序与重算冲突")
    text = model.model_to_string(num_iteration=tick)
    with weights.open("x", encoding="utf-8", newline="\n") as f:
        f.write(text)
    size = sum(t["num_leaves"] for t in model.dump_model(num_iteration=tick)["tree_info"])
    return p, dict(epochs=records, chosen=tick, parameters=None, leaves=int(size), params=params)


def logistic(train, normal, c):
    x, y = normed(train, normal, "full"), train["y"].astype(np.float64)
    # 在零点的正则 Hessian 下换坐标。原目标、未惩罚的截距与最终系数都保持不变。
    hess = np.empty((x.shape[1]+1, x.shape[1]+1), dtype=np.float64)
    hess[:-1, :-1] = .25*(x.T@x)+np.eye(x.shape[1])/c
    hess[:-1, -1] = hess[-1, :-1] = .25*x.sum(0)
    hess[-1, -1] = .25*len(y)
    factor = np.linalg.cholesky(hess/len(y))
    def coefficients(v):
        return solve_triangular(factor.T, v, lower=False)
    def objective(v):
        w = coefficients(v)
        z = x@w[:-1]+w[-1]
        r = expit(z)-y
        l = np.logaddexp(0., z)-z*y
        val = (l.sum()+.5*(w[:-1]@w[:-1])/c)/len(y)
        grad = np.r_[x.T@r+w[:-1]/c, r.sum()]/len(y)
        require(np.isfinite(val) and np.isfinite(grad).all(), "线性模型非有限")
        return val, solve_triangular(factor, grad, lower=True)
    fit = minimize(objective, np.zeros(x.shape[1]+1), jac=True, method="L-BFGS-B",
                   options=dict(maxiter=6000, ftol=1.e-13, gtol=1.e-8, maxls=60, maxcor=30))
    require(fit.success and np.isfinite(fit.x).all(), "线性求解失败")
    w = coefficients(fit.x)
    grad = float(np.max(abs(factor@fit.jac)))
    require(grad <= 1.e-5 and np.isfinite(w).all(), "逻辑回归原坐标残差异常")
    return w, dict(iterations=int(fit.nit), objective=float(fit.fun),
                   gradient=grad, status=int(fit.status))


def fixed_prob(which, w, data, normal):
    if which == "constant":
        return np.full(len(data["node"]), w[0], dtype=np.float64)
    z = normed(data, normal, "full")@w[:-1] + w[-1]
    require(np.isfinite(z).all(), "逻辑回归预测异常")
    return expit(z)


def train_fixed(job, train, val, normal, weights):
    if job.model == "constant":
        w, meta = np.array([train["y"].mean()]), {}
    else:
        w, meta = logistic(train, normal, job.config["C"])
    with weights.open("xb") as f:
        np.save(f, w, allow_pickle=False)
    p = fixed_prob(job.model, w, val, normal)
    return p, dict(parameters=len(w), epochs=[dict(epoch=1, val_auc=auc(val["y"], p))],
                   chosen=1, **meta)


def predict(job, normal, weights, data, device):
    if job.model in NEURAL:
        reproducible(job.seed)
        model = network(job, normal)
        model.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"), strict=True)
        model.to(device)
        p = probabilities(model, *device_inputs(data, normal, job.model, device))
    elif job.model in TREE:
        import lightgbm as lgb
        model = lgb.Booster(model_file=str(weights))
        p = model.predict(boosted_input(data, job.model), num_threads=CPU_THREADS)
    else:
        p = fixed_prob(job.model, np.load(weights, allow_pickle=False), data, normal)
    require(p.shape == (len(data["node"]),) and np.isfinite(p).all() and (p >= 0.).all()
            and (p <= 1.).all(), "非有效预测")
    return p


def one_fit(job, train, val, normal, primary, folder, device):
    """每一份候选都重载，在同一张卡和同一批大小复核概率、AUROC 和阈值。"""
    folder.mkdir(mode=0o700)
    weights = folder/job.filename
    start = time.time_ns()
    if job.model in NEURAL:
        p, extra = train_net(job, train, val, normal, weights, device)
    elif job.model in TREE:
        p, extra = train_tree(job, train, val, weights)
    else:
        p, extra = train_fixed(job, train, val, normal, weights)
    trained = time.time_ns()
    h = sha(weights)
    reloaded = predict(job, normal, weights, val, device)
    require(sha(weights) == h and np.array_equal(p, reloaded), "重载验证概率不完全相同")
    value = auc(val["y"], reloaded)
    curve = [r["val_auc"] for r in extra["epochs"]]
    require(1+int(np.argmax(curve)) == extra["chosen"] and
            math.isclose(value, max(curve), rel_tol=0., abs_tol=1.e-10), "选轮冲突")
    edge = threshold(val["y"], reloaded, primary, job.model == "constant")
    with (folder/"validation.npy").open("xb") as file:
        np.save(file, reloaded, allow_pickle=False)
    end = time.time_ns()
    return dict(key=job.key, model=job.model, candidate=job.candidate, config=job.config,
                seed=job.seed, start_ns=start, trained_ns=trained, end_ns=end, val_auc=value,
                threshold=edge, weights=h, val_file=sha(folder/"validation.npy"),
                val_prediction=array_hash(reloaded), reload_exact=True, **extra)
