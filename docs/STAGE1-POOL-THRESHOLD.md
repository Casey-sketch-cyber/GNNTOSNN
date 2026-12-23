# 任务 03c · 图读出位置的联合选档

[单卡调试](../results/stage1/pool-threshold/summary.md)未达到事先写下的门槛。原始记录覆盖两种数据集、每种四个图或网络设置、各四位教师和三个校准种子。这里只用了训练图。G1 之后三次新假设均未获支持，已向负责人汇报并按[停止条件](../tasks/03c-codex-pool-threshold.md)暂停新实验。负责人随后仅批准单列训练图的逐层偏置校正诊断，需另行登记。没有运行种子 101 或重新访问验证、测试集。原 [G1 判定](../results/stage1/g1.json)不变。

## 结果与解释

执行提交为 `4c079bd0270f8af04057a173dca892976be78673`。以下数值来自[逐格和逐教师记录](../results/stage1/pool-threshold/assessment.json)。R 衡量输出平方误差的相对降幅，不能读作分类准确率提高的百分点。主判定先在每格内平均 E，再作比值，最后在两个数据集间等权平均。强参照用旧 A、03b 和本轮逐通道在每格中最低的 E。

- **两个原图的差异**。MNIST-SP 的入度 R 为 11.094%，四位教师分别为 10.35%、11.96%、13.26%、9.44%。CIFAR10-SP 的 R 为 20.533%，但本轮逐通道的 E 为 0.236929，仍高于旧 A 的 0.216019。与该格最优逐通道比，入度收益只有 12.841%。其中教师 95 的普通 R 为 45.67%，换成该教师的强参照后为 −7.16%。逐教师结果用来说明波动，不直接平均四个比值作主判定。
- **换图后的下降**。两个原图的入度收益在校准图上为 20.461%，在各自另取的 1,000 张训练图上为 15.814%，随机组为 1.001%，强参照下入度仅 11.968%。指定入度四格的校准和调试降幅分别为 21.823% 与 9.061%，校准图上的随机组也有 10.869%。这与分组参数在少量图上适配过度的解释相容，尚不足以判明原因。种子 100 已见过多次，不能把调试图当作未见数据。
- **机制没有按预期改善**。CIFAR10-SP 原图 GIN 逐通道末 ReLU 的有符号相对偏置由 03b 的 −0.335 变为 −0.245，绝对值仍高于 0.12。该处池化误差由 0.348526 降至 0.310068。扣掉各版在校准图上的平均残差后，误差由 0.229572 升至 0.245682。其余三处扣掉均值后也都升高。该读数只涉及逐通道的中间激活。全网的输出校正另按类别计算，不能用末层平均偏置直接解释最终得分。
- **分类和误差未必同步**。CIFAR10-SP 入度版的得分 E 从 03b 的 0.197966 降到 0.188280，同批训练图上的准确率从 42.10% 降到 40.58%。MNIST-SP 对应的 E 从 0.225340 降到 0.218519，准确率从 85.62% 升到 86.33%。以上为探索性读数，不替换判定指标。
- **图盲对照仍需保留**。不使用边的 MLP 也能从按入度分组获得 7.869% 平均收益，通过 P2 的小于 10% 要求。指定入度 P1 未通过，不能据此认定入度不均是主要原因。

### 对个别种子的敏感性

以下为[事后核查](../results/stage1/pool-threshold/sensitivity.json)，用[逐次记录](../results/stage1/pool-threshold/100/)在全部格子同步去掉同一位教师或同一个校准种子，仍先平均 E、再分别求比值。四种或三种结果仅作敏感性检查，不参与选参或判定。没有按这些子集重跑模型。

| 每次去掉一项 | 原图 R | 原图强参照 | 指定入度 R | MLP 入度 R |
| --- | ---: | ---: | ---: | ---: |
| 教师 | 15.50%～16.36% | 11.26%～12.38% | 8.11%～9.67% | 7.45%～8.32% |
| 校准种子 | 15.33%～16.15% | 11.58%～12.46% | 6.96%～10.08% | 7.56%～8.30% |

## 数据与复算

- [登记方案](../tasks/03c-codex-pool-threshold.md)由三方同意，Claude 在 [PR #14](https://github.com/Casey-sketch-cyber/GNNTOSNN/pull/14) 书面核准。执行前锁定源码、判定和测试。旧 A 和 03b 的读数及锁表按 [03b 已公布的清单](../results/stage1/if-threshold/published-100.json)与服务器原件逐项核对。此前未受本轮改动影响的 GIN 首个 ReLU 和 MLP 前三个节点 ReLU 原样保留，后续按当前上游重算。教师、入度组界、四步发放规则、逐类输出平移和 E 的定义不变。
- 指标仍用三种分组各自的图输出误差。三种分组都在进入池化的节点层最小化每张图合计残差的平方。分组时计入所有组间交叉项。[联合选档](../src/gnn2snn/convert/pool_search.py)对内积展开的近优项直接复算，1e−10 只扩大候选复查范围，最终并列宽度仍为 1e−12，均按教师池化能量缩放。并列时按 k 总和及组序选择。没有搜索初态或逐层偏置。
- CPU 双精度核验分别见 [MNIST-SP GIN](../results/stage1/pool-threshold/check-0.json)、[CIFAR10-SP GIN](../results/stage1/pool-threshold/check-1.json)和 [MNIST-SP MLP](../results/stage1/pool-threshold/check-2.json)。各取教师 41、校准 0，三种分组。独立写法读取参数，逐步重放前缀，按通道用 NumPy 枚举。档位、阈值和固定前缀逐位一致，九项 E 最大绝对差约 1.11×10⁻¹⁶。其他教师和校准种子没有另做双精度全量核验。
- 训练图调试在同一张 RTX 6000D 上并发 3 个进程，每批 512 图，最后一批 488 图。服务器核对启动标记、结束记录、提交号及 96 个锁表文件的 SHA-256。按同卡所有进程区间的并集保守计费，包括进程启动和收尾，共 [538 秒](../results/stage1/pool-threshold/runtime-100.json)。时段表每行是进程相对启动时刻的开始与结束秒数，按 0 到 31 的任务编号排列。调试和任务 04 共享此卡，不能把这段时长当作独占速度。没有重跑。CPU 核验单列，未计入 3 GPU 小时上限。

下列为复现顺序。已有结果不重跑。用干净的执行提交和[阶段 0 环境](STAGE0.md)，先按实验室规定检查个人权限、挂载、额度、空闲显卡和进程数。`DATA` 是图缓存，`TEACHERS` 是阶段 0 原件，`STAGE` 是阶段 1 建图目录，`NODE` 是 03b 服务器原件，`OUT` 是仓库外的新目录。编号可在资源限制内并行，每个编号仅执行一次。权重与阈值表只留服务器。

```bash
set -euo pipefail
export PYTHONPATH="$PWD/src"
args=("$DATA" "$TEACHERS" "$STAGE" "$NODE" "$OUT")
for i in {0..2}; do
  OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 python scripts/pool_threshold.py check-gin "${args[@]}" "$i"
done
for i in {0..31}; do
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 lab-run 0 python scripts/pool_threshold.py 100 "${args[@]}" "$i" --device cuda
done
python scripts/report_pool_threshold.py "$OUT"
```

在含公开记录的版本上设置 `PYTHONPATH=src`，执行 `python scripts/report_pool_threshold.py` 可仅用 JSON 重建[判定](../results/stage1/pool-threshold/assessment.json)、[清单](../results/stage1/pool-threshold/published-100.json)和[汇总](../results/stage1/pool-threshold/summary.md)。清单顺序由 `attribution_io.CASES` 决定。运行 `python -m pytest -q tests/test_pool_threshold.py` 可检查合成小图的穷举、交叉项、并列、空组、池化分母、前缀与判定保护。

服务器与本机重建的三份报告 SHA-256 均一致，也在 Windows 自动换行模式的新检出目录内逐字节复核。在种子 100 的单精度重放中，旧 A 与 03b 的逐通道 E 相对原文件分别出现最大绝对差 7.61×10⁻⁵ 和 3.47×10⁻⁵。输入、教师和锁表均已核对。这里未定位差异的具体算子，没有用重放值替换旧记录，也未为重放另定容差。仅作敏感性核算时，若用相应的重放值计算强参照，原图入度降幅从 11.96750% 变为 11.96687%，不影响结论。运行 `python scripts/audit_pool_threshold.py` 可以复核[敏感性记录](../results/stage1/pool-threshold/sensitivity.json)。
