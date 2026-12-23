# 阶段 1 · 输入时序归因与收敛复核

[任务 03a](../tasks/03a-codex-stage1-attribution.md)在 [PR #12](https://github.com/Casey-sketch-cyber/GNNTOSNN/pull/12) 先登记、后核验。方案提交 `70285c5`，执行提交 `59cc963`。原[阶段 1 判定](../results/stage1/g1.json)和教师均未改。这里只检验机制，不能用到未来步的均值替代实时仿真。

## T=4 的 1,000 张训练调试图

[逐次记录与聚合表](../results/stage1/attribution/summary.md)覆盖六格 GIN 和两格 MLP。每格 4 个教师种子、3 个校准种子，校准图和调试图不重叠。下列数来自[机器判定记录](../results/stage1/attribution/assessment.json)中 `debug.families` 和 `debug.cells`，均在四舍五入前判定。

- **甲未通过**。B 把后两块输入依次换成时间均值，原图和指定入度图的逐通道输出误差分别下降 32.71% 和 20.80%。每格至少 3 个教师受益。但 B 相对 C 的净收益覆盖率分别只有 75.08% 和 61.87%，都低于预定的 80%。相对 Q 则分别为 59.66% 和 52.49%。因此不能认定时序误差集中在后两块输入。
- **乙未通过**。原图的入度收益由 A 的 8.51% 变为 B 的 8.21%、Q 的 6.24%。指定入度分别为 4.24%、3.95%、2.37%。B、Q 的随机对照均低于 10%，入度收益均低于 20%。MLP 原图的平均入度收益由 A 的 8.28% 降至 Q 的 0.59%。同 q 消除时序不足以让分组达到预期，不排除其他时序处理有助于精度。
- **丙未通过**。只让末块发脉冲的 L，末端 ReLU 误差相对 A 的比值在 MNIST-SP 为 18.67%，CIFAR10-SP 为 80.89%，后者明显超过 50%。L 与 A 比较包含所有上游误差，不能单独指认时序。
- 三项均未放行新干预的 T=4 验证。按约定本次计入 1 个不成立的攻关假设，原 C3 另列。G1 和 P1 均未通过。

## 逐层与逐种子读数

在 [CIFAR10-SP 原图 GIN](../results/stage1/attribution/debug/cifar10-sp/gin/) 四份记录中，每个块的末个 ReLU 取 `methods.A` 下 `layers.blocks.i.mlp.5.error`，先平均校准和教师，再计算入度相对逐通道的降幅。四个块依次为 64.81%、37.05%、12.90%、9.97%。这些数是不同层的局部相对误差降幅，不能相减当作误差传播的因果份额。

CIFAR10-SP 种子 12 在 [s=2](../results/stage1/attribution/debug/cifar10-sp/s2/seed12.json) 和 [s=4](../results/stage1/attribution/debug/cifar10-sp/s4/seed12.json) 占本格 A 逐通道四个教师误差和的 43.86% 和 54.76%。按原计划保留。去类别均值只作辅助读数，例如 s=4 种子 12 的 A 原误差约 0.977，去均值约 0.597，不能仅凭这对数值认定截断是原因。

## C2 的独立复核

[独立 GIN 实现](../results/stage1/attribution/check-gin.json)在 MNIST-SP 训练调试图逐块重算，核对五种干预与三种分组的输出误差及 A、L 末 ReLU 误差，21 项的最大绝对差为 2.78×10⁻¹⁷。[GIN+ 独立实现](../results/stage1/attribution/check-plus.json)复现原验证前 64 图的 T=1024，误差与原记录相差 2.17×10⁻¹⁸。

[三份调试记录](../results/stage1/attribution/c2-debug/cifar10-sp/)中，GIN 种子 12 和 GIN+ 种子 3 的 A1024 已低于 1e-3。两项还分别要求相对自身缩小至少 8 倍、至少下降 50%，三份均满足，才在原验证开头 64 图上各确认一次。下表是验证结果。

| 教师与原记录 | A，1,024 步 | A，4,096 步 | 缩小倍数 | B，1,024 步 | B 降幅 |
| --- | ---: | ---: | ---: | ---: | ---: |
| [GIN 种子 41](../results/stage1/attribution/c2-validation/cifar10-sp/gin/seed41.json) | 0.00155403 | 0.00009848 | 15.78 | 0.00043015 | 72.32% |
| [GIN 种子 12](../results/stage1/attribution/c2-validation/cifar10-sp/gin/seed12.json) | 0.00141564 | 0.00009713 | 14.58 | 0.00018258 | 87.10% |
| [GIN+ 种子 3](../results/stage1/attribution/c2-validation/cifar10-sp/gin_plus/seed3.json) | 0.00109182 | 0.00007472 | 14.61 | 0.00009855 | 90.97% |

复算 A1024 和旧值的最大相对差为 6.59×10⁻¹⁵。两项诊断都得到验证支持。这三份在更长步数下的误差显著缩小，末两块输入随时间的波动也有影响。两项的改善不能相加，不能推广成任意网络的收敛保证。原 T=1024 仍有这三份超线。

## 复查与运行边界

本机对仓库已有记录执行下列命令即可重算判定。Windows 的 `PYTHONPATH` 同样指向 `src`。省略 `--write` 时不改文件。

```bash
export PYTHONPATH="$PWD/src"
python scripts/report_attribution.py --write
```

在[原环境](STAGE0.md)的实验室服务器用干净执行提交复现，`DATA` 指向图缓存，`TEACHERS` 指向阶段 0 原件，`STAGE` 指向阶段 1 建图缓存，`OUT` 为独立个人目录。保留已完成的报告和单次运行标记。下列是运行次序，已有结果不重跑。双精度核验和 C2 用 CPU，每个进程 4 线程。普通调试在 RTX 6000D 上用单精度，各干预同一设备、同一分批，每个进程一张卡，卡上总进程数不超过 8。

```bash
args=("$DATA" "$TEACHERS" "$STAGE" "$OUT")
for phase in check-gin check-plus; do
  python scripts/attribution.py "$phase" "${args[@]}" || exit 1
done
for i in {0..31}; do
  lab-run "$CARD" python scripts/attribution.py debug "${args[@]}" "$i" --device cuda || exit 1
done
for i in 0 1 2; do
  python scripts/attribution.py c2-debug "${args[@]}" "$i" || exit 1
done
python scripts/report_attribution.py "$OUT" --debug-only
```

仅按脚本放行的编号运行对应 `validation` 或 `c2-validation`。本次仅执行后者的 0、1、2。两个单独判定的队列可并行，C2 只依赖对应三份调试记录。没有访问测试集。
