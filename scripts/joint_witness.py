"""05f 表达能力自检。直接设置参赛网络的参数，不打开正式图，不参与拟合或排名。"""
from __future__ import annotations

from itertools import product
import random
import sys

import numpy as np
import torch
from torch import nn

from jointcount.generate import graph
from jointcount.spec import TASKS, checkin
from synrace.common import check, encode, record
from synrace.neural import Bank, Net, conf, predict


def copy_channel(left, right, index, offset=0):
    left.weight[index, offset+index] = 1.
    right.weight[index, index] = 1.


def ramp(linear, index, weights, bias):
    """两行相减得 [w·x+b] 截到 [0,1]。"""
    for k, v in weights.items():
        linear.weight[index:index+2, k] = v
    linear.bias[index] = bias
    linear.bias[index+1] = bias-1.


def gin(net, task, d):
    # 0,1 = 红、绿，2 = 绿或黄，3 = 常数。GIN-0 逐层作用 (I+A)。
    net.lift.weight[3, :4] = 1.
    for step in range(1, d+1):
        a, b = net.layers[step-1].update[0], net.layers[step-1].update[3]
        if step == 1 and d > 1:
            # 根有 14 个以上的邻居，分叉点至少 5，只有中心的度恰好为 3。
            a.weight[4:7, 3] = 1
            a.bias[4:7] = torch.tensor([-3., -4., -5.])
            b.weight[3, 4:7] = torch.tensor([1., -2., 1.])
        if step < d:
            for j in (0, 1):
                copy_channel(a, b, j)
            continue
        for j in (0, 1):
            if task == "F1":
                ramp(a, 2*j, {j: 2., 2: -1.}, 1.)   # 2r−c ≥ 0
            else:
                ramp(a, 2*j, {j: 1.}, -2.)          # r ≥ 3
            b.weight[0, 2*j:2*j+2] = torch.tensor([1., -1.])
        b.bias[0] = -1.
        if d == 1:
            # 只有中心的绿色与黄色总数至少为 4。
            ramp(a, 4, {2: 1.}, -3.)
            for target in (0, 3):
                b.weight[target, 4:6] = torch.tensor([1., -1.])
            b.bias[0] = -2.
    return 1


def sage(net, task, d):
    # 不用自身分支、度特征或节点种类编码。逐层取邻居均值。
    offset = 48
    for step in range(1, d):
        a, b = net.layers[step-1].update[0], net.layers[step-1].update[3]
        for i in range(3):
            copy_channel(a, b, i, offset)
    a, b = net.layers[d-1].update[0], net.layers[d-1].update[3]
    # 对中心，x,y,m 是 r,g,c 除以同一分母。若 d=1，分母为 2c+1。
    # d=2,3 时分别为 3(c+1)、6(c+1)。故可直接测试 r>2.5，无需求除法。
    k = (1., 3., 6.)[d-1]
    for j in (0, 1):
        if task == "F1":
            ramp(a, 2*j, {offset+j: 96., offset+2: -96.}, 24.)
        else:
            coef = 5. if d == 1 else 2.5*k
            ramp(a, 2*j, {offset+j: 48.*k, offset+2: 48.*coef}, -120.)
    # m 在中心落于 [0.13,0.48]，在其它顶点为 0 或至少 0.72。
    ramp(a, 4, {offset+2: 10.}, 0.)
    ramp(a, 6, {offset+2: 10.}, -5.)
    b.weight[0, :4] = torch.tensor([1., -1., 1., -1.])
    for target in (0, 3):
        b.weight[target, 4:8] = torch.tensor([1., -1., -1., 1.])
    b.bias[0] = -2.
    return d


@torch.no_grad()
def construct(task, name):
    check(task in TASKS and name in ("gin0", "gineps", "sage"), "unknown witness")
    # 参赛网格第 0 格，原色、求和除以 100、批归一化。这里只构造推理态。
    net = Net(name, 0, 0.).eval()
    for p in net.parameters():
        p.zero_()
    for module in net.modules():
        if isinstance(module, nn.BatchNorm1d):
            module.running_mean.zero_()
            module.running_var.fill_(1.-module.eps)
            module.weight.fill_(1.)
    net.lift.weight[0, 0] = 1.
    net.lift.weight[1, 2] = 1.
    net.lift.weight[2, 2:4] = 1.
    d = int(task[-1])
    center_layer = sage(net, task, d) if name == "sage" else gin(net, task, d)
    # 第 d 层的 0 号通道为本地达标，中心层的 3 号通道为中心。
    # 类 0 得 0.5，类 1 得 max(0,2·达标中心数−中心数+1)。
    net.head[0].weight[0, 48*d] = 200.
    net.head[0].weight[0, 48*center_layer+3] = -100.
    net.head[0].bias[0] = 1.
    net.head[2].bias[0] = .5
    net.head[2].weight[1, 0] = 1.
    return net


def fixtures(task):
    """人工边界单元。背景最多两种模板，连同目标至多三种，和正式图的四种起不重合。"""
    rng = random.Random(64300+TASKS.index(task))
    for c in range(4, 12):
        for r, g in product(range(c+1), repeat=2):
            h = (14, 16, 18, 22, 24, 26)[(c+2*r+g) % 6]
            # 添加一个待判中心，强制它决定整张图的类别。
            rows = [(4, 4, 4)]*(h//2-1)+[(5, 5, 0)]*(h//2)+[(c, r, g)]
            passed = (2*r >= c and 2*g >= c) if task == "F1" else (r >= 3 and g >= 3)
            yield graph(rng, task, rows), int(passed)


def verify_task(task):
    graphs, answers = zip(*fixtures(task), strict=True)
    bank = Bank(graphs, None, "cpu").fixed()
    check(len(graphs) == 620, "coverage")
    results = {}
    for name in ("gin0", "gineps", "sage"):
        net = construct(task, name)
        logits = predict(net, bank).numpy()
        desired = np.column_stack((np.full(len(graphs), .5), answers))
        error = float(np.abs(logits-desired).max())
        correct = int((logits.argmax(1) == answers).sum())
        check(correct == len(answers) and error < .01, "witness: "+task+"/"+name)
        results[name] = dict(exact=correct, max_logit_residual=error)
    return dict(count=len(graphs), positives=sum(answers), architectures=results)


if __name__ == "__main__":
    check(sys.argv[1:] == ["witness"], "explicit action")
    base, commit = checkin()
    conf("cpu")
    torch.manual_seed(64300)
    data = dict(commit=commit, development_only=True, trained=False, official_graphs=0,
                tasks={task: verify_task(task) for task in TASKS})
    print(encode(data).decode(), end="")
    record(base/"witness.json", data)
