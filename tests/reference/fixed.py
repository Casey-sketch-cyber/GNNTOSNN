"""兼容 Python 3.8 / torch 1.6 的确定性输入与权重，不读取被测网络的输出。"""

import hashlib

import numpy as np
import torch

INPUT_SEED = 73

# 第一张图的节点 0 没有入边，第二张含自环，第三张含孤点。
GRAPHS = [
    (4, [[0, 0, 1, 1, 2, 3], [1, 2, 2, 3, 1, 1]]),
    (3, [[0, 1, 2, 1], [1, 0, 1, 1]]),
    (6, [[0, 0, 2, 3, 3, 4, 4], [2, 4, 0, 0, 2, 3, 1]]),
]


def inputs(dim):
    rng = np.random.RandomState(INPUT_SEED)
    for n, edges in GRAPHS:
        yield torch.from_numpy(rng.uniform(-1, 1, (n, dim))), torch.tensor(edges)


def fixed(name, shape):
    # 键名决定随机流，避免模块注册顺序与 torch 版本影响权重。
    seed = int(hashlib.sha256(name.encode()).hexdigest()[:8], 16)
    rng = np.random.RandomState(seed)
    if name.endswith("num_batches_tracked"):
        return torch.tensor(0)
    if name.endswith(("running_var", "inv_sigma")) or (name.endswith("weight") and len(shape) == 1):
        values = rng.uniform(0.65, 1.4, shape)
    elif name.endswith("eps"):
        values = np.full(shape, 0.17)
    else:
        scale = 0.8 / np.sqrt(shape[-1]) if len(shape) == 2 else 0.1
        values = rng.normal(0, scale, shape)
    return torch.from_numpy(values)


def fill(module, rename=lambda name: name):
    for name, value in module.state_dict().items():
        key = rename(name)
        if key is None:
            continue
        if key.endswith(".T"):
            value.copy_(fixed(key[:-2], value.T.shape).T)
        else:
            value.copy_(fixed(key, value.shape))
