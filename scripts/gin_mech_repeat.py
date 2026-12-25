"""04f 复核附录。只复测整数不一致的验证集，不改变训练或选轮。"""
import hashlib
from pathlib import Path

import numpy as np
import torch

from gin_inputs import SIZES, make_loader
from gin_mech_probe import packed_bits, unpack_bits
from gin_study import validation_count

PASSES = 10
FIRST = "gin-s-s805-T8"
PRIOR_CODE = "8d658dfec80ea9cace22da84d603b5c78cedc635"
OLD_REG = "9f913396437852523cea72be303737ccbdd7502722fb241c63185cd6f5b7fdb8"
ORIGINALS = {
    "gin-a-s801-T0": "e98e99d876445acfdde5dd29757002bcabb49ceb29ff57be8b8625380237d433",
    "gin-a-s802-T0": "5273979b9c3b088756a2acde5b284693ff9bc72d87cb582348f265944770c53d",
    "gin-a-s803-T0": "4bef34de8b91b2c62fff9c5282800d134886e22b6f812db8fc9a7d09179d0080",
    "gin-a-s804-T0": "169e3a811f4bfa19f63dd0b4233aa5e8148fe932ec0f90e84144bd84fad4b704",
    "gin-a-s805-T0": "6a9fda4af7f0337e41ab0b843b7ab10bcfd986745bced739e022b92bf511b702",
    "gin-a-s806-T0": "88e7619a7fa3d9b6eb11e3b255eabcbb55a1779ee5b636fcaeed54c2fbb3d3dc",
    "gin-s-s801-T8": "b18b6c98f7cf3d88f89fe153bd5163f67c50e3c92e357429cba75dba17b3724a",
    "gin-s-s802-T8": "77d6c71449d016c1581aebafabd7cbbc4a8ecffbb90b85143abd29c89319ad87",
    "gin-s-s803-T8": "fac8605534ddef5a49c47719c59dc312b69b10b5214ccf21b53d12ec416e98a6",
    "gin-s-s804-T8": "66d232960656843e1cacbffa0f48d9881351b9ecd834da4895d6a6e892a457bc",
    "gin-s-s805-T8": "c09c511795a2f33b5d63f7043b38fb5b55b4127bd8b4addbf4cda864c3bd10c2"
}
ADDENDUM = Path("tasks/04f-recheck.md")


def fingerprints(batch, state):
    for name in ("x", "y", "edge_index", "ptr", "batch"):
        t = getattr(batch, name)
        state.update(str((name, tuple(t.shape), t.dtype)).encode())
        state.update(t.contiguous().numpy().tobytes())


@torch.no_grad()
def repeat(model, case, val, device, count=PASSES):
    if len(val) != SIZES["val"]:
        raise ValueError("只复核验证图")
    model.eval()
    records = []
    first = None
    for i in range(count):
        hasher, preds, hits = hashlib.sha256(), [], []
        for batch in make_loader(val, case.config().batch_size, pin=device.type == "cuda"):
            fingerprints(batch, hasher)
            batch = batch.to(device, non_blocking=True)
            output = model(batch)
            preds.append(output)
            hits.append(output.argmax(-1) == batch.y.reshape(-1))
        logits = torch.cat(preds).cpu().numpy()
        if not np.isfinite(logits).all():
            raise ValueError("非有限输出")
        if first is None:
            first = logits
        bits = torch.cat(hits).cpu().numpy()
        records.append(dict(index=i+1, inputs=hasher.hexdigest(),
                            logits=hashlib.sha256(logits.tobytes()).hexdigest(),
                            max_change=float(np.abs(logits-first).max()),
                            bits=packed_bits(bits), correct=int(bits.sum())))
    return records
