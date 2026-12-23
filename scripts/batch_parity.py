"""04c 对照原 PyG 加载器，检查跨轮顺序、随机状态及真实网络的合成更新。"""
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import torch

from batch_packed import BATCH, MODES, Packed, equal_inputs, loader, materialize, synthetic
from gnn2snn.config import Config
from gnn2snn.direct_train.network import Direct
from gnn2snn.teachers.engine import optimization


def variants(original):
    prepared = materialize(original)
    return original, prepared, Packed.from_dataset(prepared)


def digest(t):
    return sha256(t.contiguous().numpy().tobytes()).hexdigest()


def iteration(train, val, gen, rng):
    torch.set_rng_state(rng)
    first = list(loader(train, gen))
    after = torch.get_rng_state()
    last = list(loader(val, None))
    return first, last, (gen.get_state(), after, torch.get_rng_state())


def snapshot(gen):
    data = BytesIO()
    torch.save((gen.get_state(), torch.get_rng_state()), data)
    data.seek(0)
    state, rng = torch.load(data, weights_only=True)
    return torch.Generator().set_state(state), rng


def check_epochs(count, seed):
    trains = variants(synthetic(count, seed))
    vals = variants(synthetic(2*BATCH+1, seed+1))
    streams = [torch.Generator().manual_seed(seed) for _ in MODES]
    torch.manual_seed(seed+2)
    rng = torch.get_rng_state()
    rows = []
    for epoch in range(1, 5):
        if epoch == 3:
            # 原 PyG 路径持续运行。额外的整块路径经一次内存序列化恢复。
            restored, restored_global = snapshot(streams[-1])
            if not torch.equal(restored_global, rng):
                raise ValueError("断点前全局随机数不符")
            streams.append(restored)
        first, last, states = iteration(trains[0], vals[0], streams[0], rng)
        if torch.equal(states[1], states[2]):
            raise ValueError("未覆盖验证迭代的全局随机数消耗")
        for i, gen in enumerate(streams[1:], 1):
            j = min(i, len(MODES)-1)
            seed_state = restored_global if epoch == 3 and i == len(MODES) else rng
            a, b, new = iteration(trains[j], vals[j], gen, seed_state)
            for x, y in zip(first+last, a+b, strict=True):
                equal_inputs(x, y)
            if not all(torch.equal(x, y) for x, y in zip(states, new, strict=True)):
                raise ValueError("数据生成器或全局随机状态与 PyG 不同")
            del a, b
        rows.append(dict(epoch=epoch, train_batches=len(first), val_batches=len(last),
                         batch_checks=(len(first)+len(last))*(len(streams)-1),
                         tail=first[-1].num_graphs, runs=len(streams)-1,
                         restored=epoch >= 3, sampler=digest(states[0]),
                         global_train=digest(states[1]), global_val=digest(states[2]),
                         order=digest(torch.cat([x.x[x.ptr[:-1]] for x in first]))))
        rng = states[-1]
        del first, last
    return dict(graphs=count, epochs=rows, equal=True)


def identical(a, b, message):
    if a.dtype != b.dtype or not torch.isfinite(a).all() or not torch.equal(a, b):
        raise ValueError(message)


def check_updates(model, use_dropout, seed):
    cfg = Config.load(Path("configs/cifar10-sp")/(model+".json"))
    opt = json.loads((Path("configs/direct/cifar10-sp")/(model+".json")).read_bytes())
    cfg = replace(cfg, lr=cfg.lr*opt["factor"], dropout=cfg.dropout if use_dropout else 0.)
    datasets = variants(synthetic(2*BATCH+1, seed))
    runs = []
    for data in datasets:
        torch.manual_seed(seed)
        net = Direct(cfg, opt["steps"], opt["threshold"], opt["kind"]).double().train()
        optimizer, _ = optimization(net, cfg)
        stream = torch.Generator().manual_seed(seed)
        records = []
        for batch in loader(data, stream):
            optimizer.zero_grad(set_to_none=True)
            batch.x = batch.x.double()
            pred = net(batch)
            loss = torch.nn.functional.cross_entropy(pred, batch.y.reshape(-1))
            loss.backward()
            state = {"logits": pred.detach().clone(), "loss": loss.detach().clone()}
            for k, p in net.named_parameters():
                if p.grad is None:
                    raise ValueError(f"{k} 无梯度")
                state["grad."+k] = p.grad.detach().clone()
            if cfg.clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.clip_norm)
            optimizer.step()
            state.update({"state."+k: v.detach().clone() for k, v in net.state_dict().items()})
            state["rng"] = torch.get_rng_state()
            records.append(state)
        runs.append(records)
    for candidate in runs[1:]:
        for left, right in zip(runs[0], candidate, strict=True):
            if set(left) != set(right):
                raise ValueError("参数或缓冲区缺项")
            for key in left:
                identical(left[key], right[key], f"{key} 更新不一致")
    return dict(model=model, dropout=cfg.dropout, seed=seed, steps=opt["steps"],
                batches=len(runs[0]), gradients=sum(k.startswith("grad.") for k in runs[0][0]),
                updates=len(runs[0])*(len(runs)-1), equal=True, maximum_absolute_error=0.)
