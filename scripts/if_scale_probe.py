"""04n 在训练态重置 BN 和权重，测量指定锚点的一次全新 Adam 响应。"""
import math
import os
from contextlib import contextmanager

import torch
from torch.nn.functional import cross_entropy

from gin_learn import optimizer, parameters
from gin_noise import require
from gnn2snn.direct_train.network import Steps
from gnn2snn.teachers.state import seed_all
from if_scale_data import ANCHOR, AT, GRID, construct, head_keys, readouts


@contextmanager
def deterministic_train(device):
    """这里必须保持批内归一化。旧的验证上下文会切换到评估态。"""
    cuda = device.type == "cuda"
    require(not cuda or os.environ.get("CUBLAS_WORKSPACE_CONFIG") == ":4096:8", "CUDA 配置错误")
    active = torch.are_deterministic_algorithms_enabled()
    warn = torch.is_deterministic_algorithms_warn_only_enabled()
    bn, bench = torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark
    with torch.random.fork_rng(devices=[device] if cuda else []):
        try:
            torch.use_deterministic_algorithms(True)
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
            yield
        finally:
            torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = bn, bench
            torch.use_deterministic_algorithms(active, warn_only=warn)


def snapshot(model):
    return {name: val.detach().clone() for name, val in model.state_dict().items()}


def finite(fields):
    out = torch.stack([v.double() for v in fields.values()]).tolist()
    require(all(math.isfinite(v) for v in out), "探针出现非有限值")
    return dict(zip(fields, out, strict=True))


def spread(z):
    return z.double().std(-1, correction=0).mean()


def variations(fields, stem, z):
    z = z.double()
    fields[stem] = spread(z)
    fields[stem+"_c"] = spread(z - z.mean(dim=0, keepdim=True))


def capture(model, family, batch, fields):
    features, handles = {}, []

    def inputs(name):
        def save(module, args):
            x = args[0].detach()
            if x.ndim == 2:
                x = x.unsqueeze(0)
            features[name] = x
        return save

    def firing(name):
        def record(module, args, output):
            x = args[0].detach()
            out = output.detach()
            fields[name+".silent"] = (out == 0).all(0).float().mean()
            fields[name+".full"] = (out == 1).all(0).float().mean()
            fields[name+".rate"] = out.mean()
            fields[name+".current_mean"] = x.mean()
            fields[name+".current_sd"] = x.std(correction=0)
        return record

    for name in readouts(family):
        handles.append(model.get_submodule(name).register_forward_pre_hook(inputs(name)))
    for name, mod in model.named_modules():
        if isinstance(mod, Steps):
            handles.append(mod.register_forward_hook(firing(name)))
    try:
        raw = model(batch)
    finally:
        for handle in handles:
            handle.remove()
    require(tuple(features) == readouts(family), "读出位置变化")
    length = max(x.size(0) for x in features.values())
    # GIN 的第 0 个头是静态的，其他四个头可能有时间维。
    x = torch.cat([v.expand(length, -1, -1) for v in features.values()], dim=-1)
    fields["input_norm"] = x.norm(dim=-1).mean()
    fields["nonzero"] = (x != 0).float().mean()
    fields["coverage"] = (x != 0).any(-1).any(0).float().mean()
    return raw


def stepper(model, cfg):
    opt, _ = optimizer(model, cfg)
    require(type(opt) is torch.optim.Adam and all(
        g["weight_decay"] == 0 and g["eps"] == 1.e-8 and g["lr"] == .004
        for g in opt.param_groups), "Adam 配置变化")
    return opt


def check_update(model, opt):
    # 联合检查所有梯度、参数、BN 浮点缓冲区和 Adam 矩。
    tensors = [v for v in model.state_dict().values() if v.is_floating_point()]
    tensors += [p.grad for p in model.parameters()]
    tensors += [s[k] for s in opt.state.values() for k in ("exp_avg", "exp_avg_sq")]
    require(torch.isfinite(torch.cat([v.reshape(-1) for v in tensors])).all().item(),
            "Adam 更新出现非有限值")


def layer_statistics(fields, model, base):
    for name, param in model.named_parameters():
        grad = param.grad
        require(grad is not None, "没有梯度 "+name)
        delta = param.detach().double() - base[name].double()
        fields[name+".rms"] = grad.double().square().mean().sqrt()
        fields[name+".zero"] = (grad == 0).float().mean()
        fields[name+".lt_eps"] = (grad.abs() < 1e-8).float().mean()
        fields[name+".lt_10eps"] = (grad.abs() < 1e-7).float().mean()
        fields[name+".change"] = delta.square().mean().sqrt()


def measure(model, job, base, batch, divisor):
    require(all(m.training for m in model.modules()) and torch.are_deterministic_algorithms_enabled(),
            "探针必须在确定性训练态执行")
    names = head_keys(job.family)
    fields = {}
    model.load_state_dict(base)
    opt = stepper(model, job.config())
    opt.zero_grad(set_to_none=True)
    raw = capture(model, job.family, batch, fields)
    z = raw / divisor
    loss = cross_entropy(z, batch.y.reshape(-1))
    loss.backward()
    opt.step()
    check_update(model, opt)
    updated = snapshot(model)
    layer_statistics(fields, model, base)
    with torch.no_grad():
        fields["loss"] = loss.detach()
        variations(fields, "raw", raw)
        variations(fields, "sigma", z)
        fields["max_abs"] = z.abs().max()
        logp = z.double().log_softmax(-1)
        fields["entropy"] = -(logp * logp.exp()).sum(-1).mean()
        fields["confidence"] = logp.exp().amax(-1).mean()
        effects = {}
        for group in ("head", "body", "all"):
            state = dict(base)
            for key, _ in model.named_parameters():
                if group == "all" or (key in names) == (group == "head"):
                    state[key] = updated[key]
            model.load_state_dict(state)
            effects[group] = (model(batch)/divisor).double() - z.double()
            variations(fields, "D" if group == "head" else group, effects[group])
        bias = sum(updated[k].double()-base[k].double() for k in sorted(names)
                   if k.endswith(".bias"))/divisor
        fields["bias"] = spread(bias)
        variations(fields, "weight", effects["head"]-bias)
        model.load_state_dict(base)
        model.zero_grad(set_to_none=True)
        require(torch.equal(model(batch), raw.detach()), "重置后前向不一致")
        model.load_state_dict(base)
    return finite(fields)


def warm(model, cfg, train, ids, device, divisor, keep):
    opt = stepper(model, cfg)
    saved, curve = {}, []
    for i, indices in enumerate(ids, 1):
        batch = train(indices).to(device)
        opt.zero_grad(set_to_none=True)
        z = model(batch)/divisor
        loss = cross_entropy(z, batch.y.reshape(-1))
        fields = {"loss": loss.detach()}
        variations(fields, "sigma", z.detach())
        curve.append(finite(fields))
        loss.backward()
        opt.step()
        check_update(model, opt)
        if keep and i in AT:
            saved[i] = snapshot(model)
    return saved, curve


def divisors(job):
    if not job.steps:
        return (1.,)
    return (GRID if job.family == "gcn" else (1.,)) + (100.,)


def probe(job, train, ids, device):
    require(tuple(ids.shape) == (136, 128), "批次范围不符")
    seed_all(job.seed)
    model = construct(job).to(device).train()
    count, init = parameters(model)
    saved = {0: snapshot(model)}
    curves, rows = {}, []
    with deterministic_train(device):
        if job.steps:
            for d in (1., 100.):
                model.load_state_dict(saved[0])
                states, curves[str(d)] = warm(model, job.config(), train, ids[:128], device,
                                               d, d == ANCHOR[job.family])
                saved.update(states)
        for stage, base in saved.items():
            for k, indices in enumerate(ids[128:], 129):
                batch = train(indices).to(device)
                for d in divisors(job):
                    fields = measure(model, job, base, batch, d)
                    rows.append(dict(stage=stage, batch=k, d=d, fields=fields))
    return dict(parameters=count, init=init, warm=curves, rows=rows)
