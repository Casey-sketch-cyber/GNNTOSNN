"""方案里冻结的输出误差。"""

from torch import Tensor


def output_error(reference: Tensor, actual: Tensor) -> float:
    if reference.shape != actual.shape:
        raise ValueError("输出形状不一致")
    denominator = reference.square().sum()
    if denominator == 0:
        raise ValueError("参考输出全为零，无法定义相对误差")
    return ((reference - actual).square().sum() / denominator).item()
