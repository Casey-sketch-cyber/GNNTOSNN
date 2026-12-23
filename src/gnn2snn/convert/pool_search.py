"""03c。图级误差不在组间拆开。四维枚举用内积，近最优候选再直接求和。"""

import torch

from gnn2snn.convert.if_threshold import grid

TIE = 1e-12
BAND = 1e-10  # 只扩展复算范围，不能据此选档


def unique_vectors(s):
    """[通道, 组, 档位, 图]。先用和筛重复对，再逐项判断是否相同。"""
    shape = s.shape[:-1]
    v = s.flatten(0, 1)
    total = v.sum(-1)
    same = torch.triu(total[:, :, None] == total[:, None, :], diagonal=1)
    b, i, j = torch.where(same)
    mask = torch.ones_like(total, dtype=torch.bool)
    for batch in range(0, len(b), 8192):
        sl = slice(batch, batch + 8192)
        p, q, r = b[sl], i[sl], j[sl]
        dup = (v[p, q] == v[p, r]).all(-1)
        mask[p[dup], r[dup]] = False
    return mask.view(shape)


def single(s, scale):
    """同一档位供所有样本使用；按非负原损失选最小 k。"""
    loss = s.square().sum(-1)
    tied = loss <= loss.amin(1, keepdim=True) + TIE * scale[:, None]
    return tied.long().argmax(1)


def gram_losses(s, valid):
    """按 (0,1) 和 (2,3) 配对展开十项，交叉项的系数为 2。"""
    n, _, size, _ = s.shape
    v = s.flatten(1, 2)
    mat = torch.bmm(v, v.transpose(1, 2)).view(n, 4, size, 4, size)

    def pair(i, j):
        x = mat[:, i, :, i, :].diagonal(dim1=-2, dim2=-1)
        y = mat[:, j, :, j, :].diagonal(dim1=-2, dim2=-1)
        cost = x[:, :, None] + y[:, None, :] + 2 * mat[:, i, :, j, :]
        ok = valid[:, i, :, None] & valid[:, j, None, :]
        return cost.masked_fill_(~ok, torch.inf)

    out = pair(0, 1)[:, :, :, None, None] + pair(2, 3)[:, None, None, :, :]
    out.add_(mat[:, 0, :, 2, :][:, :, None, :, None], alpha=2)
    out.add_(mat[:, 0, :, 3, :][:, :, None, None, :], alpha=2)
    out.add_(mat[:, 1, :, 2, :][:, None, :, :, None], alpha=2)
    out.add_(mat[:, 1, :, 3, :][:, None, :, None, :], alpha=2)
    return out.flatten(1)


def _joint_chunk(s, scale, valid):
    n, _, base, _ = s.shape
    expanded = gram_losses(s, valid)
    bound = expanded.amin(1) + BAND * scale
    row, index = torch.where(expanded <= bound[:, None])
    # 再按各图合计的真实平方和比较。不能用裁零后的内积结果选档。
    digits = [(index // base**p) % base for p in (3, 2, 1, 0)]
    exact = s.new_empty(len(index))
    for start in range(0, len(index), 8192):
        sl = slice(start, start+8192)
        total = sum(s[row[sl], j, digits[j][sl]] for j in range(4))
        exact[sl] = total.square().sum(1)
    best = s.new_full((n,), torch.inf)
    best.scatter_reduce_(0, row, exact, reduce="amin")
    if not torch.isfinite(best).all():
        raise ValueError("图级候选无有限最小值")
    rank = sum(digits)*base**4 + index
    inf = torch.iinfo(torch.long).max
    tied = exact <= best[row] + TIE * scale[row]
    winner = row.new_full((n,), inf)
    winner.scatter_reduce_(0, row, rank.masked_fill(~tied, inf), reduce="amin")
    chosen = rank == winner[row]
    diff = (exact[chosen] - expanded[row[chosen], index[chosen]]).abs()
    if len(diff) != n or (diff > TIE * scale[row[chosen]]).any():
        raise ValueError("内积枚举与直接非负损失不符")
    return torch.stack([(winner // base**p) % base for p in (3, 2, 1, 0)])


def joint(s, scale):
    """每个通道独立枚举四组档位。重复列保留最小 k，空组先固定 k=0。"""
    if (s.ndim != 4 or s.size(1) != 4 or s.dtype != torch.double or
            not torch.isfinite(s).all() or not torch.isfinite(scale).all() or (scale < 0).any()):
        raise ValueError("图误差表不符")
    active = torch.where(scale > 0)[0]
    result = torch.zeros(4, len(s), device=s.device, dtype=torch.long)
    step = 8 if s.is_cuda else 2
    if len(active):
        valid = unique_vectors(s)
        for ids in active.split(step):
            result[:, ids] = _joint_chunk(s[ids], scale[ids], valid[ids])
    return result


def contributions(currents, target, group, batch, counts, *, mean):
    """对各档位先累计每张图的整数发放次数，再乘 θ/4，返回逐图残差。"""
    if (len(currents) != 4 or target.ndim != 2 or not torch.isfinite(target).all()
            or (target < 0).any() or (counts <= 0).any()
            or any(x.shape != target.shape or not torch.isfinite(x).all() for x in currents)):
        raise ValueError("图、激活或四步电流无效")
    if group is not None and (group.shape != batch.shape or ((group < 0) | (group > 3)).any()):
        raise ValueError("入度或随机分组不符")
    num = 1 if group is None else 4
    key = batch if group is None else batch*num + group
    k = len(counts)*num
    target_sum = target.new_zeros((k, target.size(1)), dtype=torch.double)
    target_sum.index_add_(0, key, target.double())
    truth = target_sum.view(len(counts), num, -1)
    levels = grid(target.amax(0))
    residual = []
    for block in levels.split(4):
        level = block[:, None, :]
        charge = level/2
        n = torch.zeros_like(level, dtype=torch.int32)
        for x in currents:
            charge = charge + x
            spike = charge >= level
            n = n + spike
            charge = charge - spike * level
        total = n.new_zeros(k, len(block), target.size(1))
        total.index_add_(0, key, n.transpose(0, 1))
        diff = total * (block.double()/4) - target_sum[:, None, :]
        residual.append(diff)
    s = torch.cat(residual, 1).view(len(counts), num, len(levels), -1)
    if mean:
        truth = truth / counts[:, None, None]
        s = s / counts[:, None, None, None]
    scale = truth.sum(1).square().sum(0)
    if not torch.isfinite(s).all() or not torch.isfinite(scale).all():
        raise ValueError("非有限图级残差")
    return levels, s.permute(3, 1, 2, 0).contiguous(), scale


def choose_pooled(currents, target, group, graph, *, mean):
    levels, s, scale = contributions(currents, target, group, graph.batch,
                                     graph.ptr.diff(), mean=mean)
    if group is None:
        k = single(s[:, 0], scale)
        return levels.gather(0, k[None])[0], k
    k = joint(s, scale)
    empty = torch.bincount(group, minlength=4) == 0
    if empty.any():
        k[empty] = single(s.sum(1), scale)
    return levels.gather(0, k), k
