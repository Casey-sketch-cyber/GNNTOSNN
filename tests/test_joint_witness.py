"""独立结构样例验证。只用新造的输入，不读取参赛数据。"""
import random

import pytest
import torch

from joint_witness import construct
from jointcount.generate import graph
from synrace.neural import Bank, predict


@pytest.mark.parametrize("task", ["C1", "F1", "C2", "C3"])
def test_constructed_networks(task):
    rng = random.Random(995)
    graphs, target = [], []
    for h in (14, 16, 18, 22, 24, 26):
        for count in (0, 1, h//2-1, h//2, h//2+1, h):
            rows = []
            for i in range(h):
                c = rng.randint(4, 11)
                threshold = (c+1)//2 if task == "F1" else 3
                if i < count:
                    r, g = rng.randint(threshold, c), rng.randint(threshold, c)
                else:
                    r, g = rng.randint(0, threshold-1), rng.randint(0, c)
                rows.append((c, g, r) if rng.randrange(2) else (c, r, g))
            rng.shuffle(rows)
            graphs.append(graph(rng, task, rows))
            target.append([.5, max(0, 2*count-h+1)])
    batches = Bank(graphs, None, "cpu").fixed()
    for name in ("gin0", "gineps", "sage"):
        model = construct(task, name)
        assert model.k == 4 and model.pool == "sum"
        torch.testing.assert_close(predict(model, batches), torch.tensor(target), rtol=0., atol=.005)
