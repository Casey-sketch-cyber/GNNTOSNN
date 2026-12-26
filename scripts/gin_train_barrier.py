"""同卡训练进程在最后一次设备检查和重载后共同退出，保留原设备守卫。"""
from contextlib import contextmanager

import torch


def barrier(n):
    return torch.multiprocessing.get_context("spawn").Barrier(n, timeout=None)


@contextmanager
def together(gate):
    try:
        yield
        gate.wait()
    except BaseException:
        gate.abort()
        raise
