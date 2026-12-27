"""05a 的固定可见输入。特征计算不接受标签、组号或标识符。"""
import numpy as np

from forum_archive import require
from forum_tree import N, DAY, WEEK

TIME_NAMES = ("age", "since_root", "since_prev", "to_cut", "hour_sin", "hour_cos", "week_sin", "week_cos")
TREE_NAMES = ("root", "rank", "parent", "rank_jump", "depth", "children", "since_parent")
NODE_NAMES = TIME_NAMES + TREE_NAMES
PACE = ("log_duration", "log_gap_min", "log_gap_mean", "log_gap_max", "log_gap_sd",
        "log_gap_q25", "log_gap_q50", "log_gap_q75", "log_first4", "log_second4", "log_third4",
        "log_last4", "pace_delta", "last_minute", "last_five_minutes", "last_hour")
SHAPE = ("branches", "leaves", "max_depth", "mean_depth", "depth_sd", "max_children",
         "second_children", "third_children", "child_sd", "child_entropy", "biggest_branch",
         "branch_entropy", "mean_parent_distance", "latest4_same_branch_pairs", "latest4_branches",
         "latest4_parent_is_recent", "latest4_root_children", "latest4_mean_depth",
         "latest4_previous_branch", "late_branch_overlap", "latest4_repeat_parent", "mean_pair_distance")
TIME_WIDTH = N*len(TIME_NAMES)+len(PACE)
FULL_WIDTH = TIME_WIDTH+N*len(TREE_NAMES)+len(SHAPE)


def entropy(counts):
    p = counts/16
    return -np.sum(p*np.log(np.where(p > 0, p, 1)), axis=1)


def features(pub, ts, parent):
    n = len(pub)
    idx = np.arange(N)
    order = np.arange(n)
    require(pub.shape == (n,) and ts.shape == parent.shape == (n, N) and
            np.all(ts[:, 0] >= pub) and np.all(np.diff(ts, axis=1) >= 0), "可见时间异常")
    require(np.all(parent[:, 0] == 0) and np.all(parent >= 0)
            and np.all(parent[:, 1:] < idx[1:]), "前缀父位置冲突")
    delta = ts[:, 1:]-ts[:, :-1]
    hour = ts % DAY * (2*np.pi/DAY)
    week = ts % WEEK * (2*np.pi/WEEK)
    timing = np.stack((np.log1p(ts-pub[:, None]), np.log1p(ts-ts[:, :1]),
                       np.log1p(np.diff(ts, axis=1, prepend=ts[:, :1])), np.log1p(ts[:, -1:]-ts),
                       np.sin(hour), np.cos(hour), np.sin(week), np.cos(week)), axis=2)
    early = np.log1p(ts[:, 4]-ts[:, 0])
    late = np.log1p(ts[:, 16]-ts[:, 12])
    pace = np.column_stack([np.log1p(ts[:, 16]-ts[:, 0]), np.log1p(delta.min(1)),
                            np.log1p(delta.mean(1)), np.log1p(delta.max(1)), np.log1p(delta.std(1)),
                            np.log1p(np.quantile(delta, [.25, .5, .75], axis=1).T),
                            early, np.log1p(ts[:, 8]-ts[:, 4]), np.log1p(ts[:, 12]-ts[:, 8]), late,
                            early-late] + [((ts[:, -1:]-ts[:, 1:]) < x).sum(1) for x in (60, 300, 3600)])
    time = np.column_stack((timing.reshape(n, -1), pace))
    children = np.zeros((n, N), dtype=np.int64)
    levels = np.zeros_like(children)
    branches = np.zeros_like(children)
    subtree = np.ones_like(children)
    for i in range(1, N):
        p = parent[:, i]
        children[order, p] += 1
        levels[:, i] = levels[order, p]+1
        branches[:, i] = np.where(p == 0, i, branches[order, p])
    for i in range(N-1, 0, -1):
        subtree[order, parent[:, i]] += subtree[:, i]
    age = ts-np.take_along_axis(ts, parent, axis=1)
    tree = np.stack((np.broadcast_to(idx == 0, parent.shape), np.broadcast_to(idx, parent.shape),
                     parent, idx-parent, levels, children, np.log1p(age)), axis=2)
    node = np.concatenate([timing, tree], axis=2)
    branch_sizes = subtree[:, 1:] * (parent[:, 1:] == 0)
    top = np.sort(children, axis=1)[:, ::-1]
    last = branches[:, -4:]
    same = last[:, :, None] == last[:, None, :]
    distinct = np.sum(~np.tril(same, -1).any(2), axis=1)
    distances = (subtree[:, 1:]*(N-subtree[:, 1:])).sum(1)/(N*(N-1)/2)
    shape = np.column_stack([
        children[:, 0], (children == 0).sum(1), levels.max(1), levels.mean(1), levels.std(1),
        top[:, :3], children.std(1), entropy(children), branch_sizes.max(1), entropy(branch_sizes),
        (idx[1:]-parent[:, 1:]).mean(1), np.tril(same, -1).sum((1, 2)), distinct,
        (parent[:, -4:] >= 9).sum(1), (parent[:, -4:] == 0).sum(1), levels[:, -4:].mean(1),
        (last == branches[:, -5:-1]).sum(1), (last[:, :, None] == branches[:, None, 9:13]).any(2).sum(1),
        np.tril(parent[:, -4:, None] == parent[:, None, -4:], -1).sum((1, 2)), distances])
    full = np.column_stack((time, tree.reshape(n, -1), shape))
    require(np.all(children.sum(1) == 16) and np.all(branch_sizes.sum(1) == 16)
            and np.all(subtree[:, 0] == N) and time.shape == (n, TIME_WIDTH)
            and full.shape == (n, FULL_WIDTH) and node.shape == (n, N, len(NODE_NAMES))
            and np.isfinite(full).all(), "前缀派生量或维数不符")
    return node.astype(np.float32), full.astype(np.float32)


def tensors(pub, ts, parent):
    node = np.empty((len(pub), N, len(NODE_NAMES)), dtype=np.float32)
    full = np.empty((len(pub), FULL_WIDTH), dtype=np.float32)
    for first in range(0, len(pub), 4096):
        q = slice(first, first+4096)
        node[q], full[q] = features(pub[q], ts[q], parent[q])
    return {"node": node, "full": full, "parent": parent.astype(np.int16)}


def scaler(train):
    """仅在 T 的原始张量拟合，线性模型用表格统计，神经模型用节点统计。"""
    out = {}
    for k in ("node", "full"):
        x = train[k].reshape(-1, train[k].shape[-1])
        mu = np.mean(x, axis=0, dtype=np.float64)
        sd = np.std(x, axis=0, dtype=np.float64)
        out[k+"_mu"] = mu
        out[k+"_sd"] = np.where(sd > 1.e-7, sd, 1.)
    degree = train["node"][:, :, NODE_NAMES.index("children")].astype(np.float64)
    degree[:, 1:] += 1
    out["degree_log"] = np.array([np.log1p(degree).mean()], dtype=np.float64)
    return out
