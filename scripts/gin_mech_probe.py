"""04f 评估模式体检。只进入训练与验证，不保存图、预测类别或分数向量。"""
from functools import partial
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from gin_inputs import SIZES, make_loader
from gin_mechanism import Static, Steps
from gin_study import validation_count

WINDOW = 512


def packed_bits(hits):
    return np.packbits(hits, bitorder="little").tobytes().hex()


def unpack_bits(text, size=5000):
    bits = np.unpackbits(np.frombuffer(bytes.fromhex(text), dtype=np.uint8), bitorder="little")
    if len(text) != (size+7)//8*2 or len(bits) < size or np.any(bits[size:]):
        raise ValueError("验证位图长度或尾部错误")
    return bits[:size]


class Activities:
    """每个输入图只计一次。计数先沿时间轴求均值，残差幅度在时域直接统计。"""

    def __init__(self, model, variant):
        self.variant = variant
        self.counts, self.blocks, self.handles = {}, {}, []
        for name, mod in model.named_modules():
            if isinstance(mod, (nn.ReLU, Static, Steps)):
                self.handles.append(mod.register_forward_hook(partial(self.activation, name)))
        for idx, block in enumerate(model.blocks):
            self.handles.append(block.register_forward_hook(partial(self.residual, idx)))

    def activation(self, name, mod, args, y):
        value = y.mean(0) if y.ndim == 3 else y
        factor = 2 if self.variant == "twice" and name.endswith(".gate") else 1
        discrete = isinstance(mod, Steps) or isinstance(mod, Static) and mod.variant == "grid"
        capped = discrete or isinstance(mod, Static) and mod.variant in ("clip", "dead")
        if name not in self.counts:
            self.counts[name] = [0, [], capped, discrete, factor]
        data = self.counts[name]
        data[0] += value.numel()
        fields = [value.sum(), value.square().sum(), (value == 0).sum()]
        if capped:
            fields.append((value == factor).sum())
        if discrete:
            fields.extend((value == k*factor/8).sum() for k in range(9))
        data[1].append(torch.stack(fields).double())

    def residual(self, idx, mod, args, y):
        x = args[0].expand_as(y)
        data = self.blocks.setdefault(str(idx), [0, []])
        data[0] += y.numel()
        data[1].append(torch.stack([t.square().sum() for t in (x, y, y-x)]).double())

    def finish(self):
        for handle in self.handles:
            handle.remove()
        layers, blocks = {}, {}
        for name, (n, rows, cap, discrete, factor) in self.counts.items():
            total, power, zeros, *more = torch.stack(rows).sum(0).tolist()
            item = dict(n=n, mean=total/n, rms=math.sqrt(power/n), silent=int(zeros),
                        saturated=int(more[0]) if cap else None,
                        histogram=list(map(int, more[1:])) if discrete else None,
                        maximum=factor if cap else None)
            if discrete and sum(item["histogram"]) != n:
                raise ValueError("非九档输出")
            layers[name] = item
        for name, (n, rows) in self.blocks.items():
            parts = torch.stack(rows).sum(0).tolist()
            blocks[name] = dict(n=n, **dict(zip(("input", "output", "change"),
                                                 [math.sqrt(s/n) for s in parts], strict=True)))
        return dict(graphs=WINDOW, layers=layers, blocks=blocks)


@torch.no_grad()
def measure(model, case, pair, device):
    model.eval()
    report = {}
    bs = case.config().batch_size
    for split, dataset in zip(("train", "val"), pair, strict=True):
        if len(dataset) != SIZES[split]:
            raise ValueError("划分长度错误")
        collector = Activities(model, case.variant) if split == "train" else None
        correct, totals = [], []
        loader = make_loader(dataset, bs, pin=device.type == "cuda")
        for i, batch in enumerate(loader, 1):
            batch = batch.to(device, non_blocking=True)
            y = batch.y.reshape(-1)
            logits = model(batch)
            pred = logits.argmax(-1)
            correct.append(pred == y)
            ce = F.cross_entropy(logits, y, reduction="none")
            confidence = logits.softmax(-1).amax(-1)
            centered = logits - logits.mean(-1, keepdim=True)
            totals.append(torch.stack([ce.double().sum(), confidence.double().sum(),
                                       centered.double().square().mean(-1).sum()]))
            if collector and i * bs == WINDOW:
                report["activities"] = collector.finish()
                collector = None
        array = torch.cat(correct).cpu().numpy()
        ce, conf, power = torch.stack(totals).sum(0).tolist()
        n = len(array)
        if n != SIZES[split] or collector or not all(math.isfinite(x) for x in (ce, conf, power)):
            raise ValueError("评估未完成或非有限")
        result = dict(n=n, correct=int(array.sum()), ce=ce/n, confidence=conf/n,
                      logit_rms=math.sqrt(power/n))
        if split == "val":
            result["bits"] = packed_bits(array)
        report[split] = result
    return report


def check_probe(record, case, row, *, replayed=False):
    for split in ("train", "val"):
        data = record[split]
        if (data["n"] != SIZES[split] or type(data["correct"]) is not int
                or not 0 <= data["correct"] <= data["n"]
                or not 0 <= data["confidence"] <= 1 or not all(
                    math.isfinite(data[k]) and data[k] >= 0 for k in ("ce", "logit_rms"))):
            raise ValueError("体检结果无效")
    v = record["val"]
    if int(unpack_bits(v["bits"]).sum()) != v["correct"]:
        raise ValueError("验证位图与计数不一致")
    if abs(v["correct"]-validation_count(row["val_score"])) != int(replayed):
        raise ValueError(f"{case.key} 验证整数不一致，隔离待复核")
    acts = record["activities"]
    if (acts["graphs"] != WINDOW or len(acts["layers"]) != (8 if case.family == "gin" else 21)
            or len(acts["blocks"]) != case.config().layers):
        raise ValueError("激活计数范围不符")
    for item in acts["layers"].values():
        n, sat, hist = item["n"], item["saturated"], item["histogram"]
        if (n <= 0 or not 0 <= item["silent"] <= n or (sat is not None and not 0 <= sat <= n)
                or (hist is not None and (len(hist) != 9 or sum(hist) != n or min(hist) < 0
                    or hist[0] != item["silent"] or hist[-1] != sat))
                or not all(0 <= item[k] < math.inf for k in ("mean", "rms"))):
            raise ValueError("激活统计错误")
    return record
