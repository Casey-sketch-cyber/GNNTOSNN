# 阶段 1 体检

[汇总表](../results/stage1/summary.md) · [未舍入判定](../results/stage1/g1.json) · [任务口径](../tasks/03-codex-stage1.md)

## 结论

- **G1 未通过**。GIN 原图 T=4，按入度分组相对逐通道的误差下降为 MNIST-SP 7.706%、CIFAR10-SP 8.070%，两者平均 7.888%，随机分组 −0.073%。四个教师种子单独看，仅 95 通过。CIFAR10-SP 种子 95 的逐通道误差仅 0.00558，降幅 40.39%，不能直接平均四个百分比。先平均误差再算比例。双精度与单精度各数据集降幅最大差 0.006 个百分点以内。
- **P1 未通过，P2、P3 通过**。指定入度的 s=2、4 平均降幅 3.794%，随机 −0.075%。MLP 也有 8.786% 降幅。s=0 到 s=4，逐通道误差从 0.279264 增到 0.466935。入度不均能增加误差，但分组没有消除大部分误差，原图上的收益也可能与节点内容有关。
- **C1 通过**。10 个 GNN 组合 T=32 限定层间 0/1 脉冲时平均掉 68.229 个点，仅截负值掉 69.095 个点。仅替换 ReLU 的仿真（如 SpikingJelly ann2snn）在相同阈值和初始膜电位下与拆分版相同，层间仍可传有符号实数，阈值覆盖激活时可随 T 增大收敛。不能推广到所有替换方式。
- **C2 未通过**。拆分前激活最大差 3.13×10⁻¹³。T=1024 有 3/48 份输出误差超过 0.001，均为 CIFAR10-SP。[GIN](../results/stage1/conversion/cifar10-sp/gin.json) 种子 41、12 分别为 0.001554、0.001416，[GIN+](../results/stage1/conversion/cifar10-sp/gin_plus.json) 种子 3 为 0.001092。三者从 T=256 到 1024 误差继续下降，提示有限步长下仍有误差，不能据此判定拆分不精确。

## 解读边界

- [CIFAR10-SP GIN 种子 95](../results/stage1/conversion/cifar10-sp/gin.json)的逐通道 T=4 输出误差仅 0.00558，准确率却下降 27.22 个百分点，预测一致率为 28.42%。小输出误差不能保证分类结果一致。
- 不用图边的 MLP 在 [MNIST-SP](../results/stage1/conversion/mnist-sp/mlp.json) 和 [CIFAR10-SP](../results/stage1/conversion/cifar10-sp/mlp.json) 上，分组分别使误差下降 13.55% 和 4.03%。P2 按两者平均通过。原图上的收益还可能来自入度与节点特征的相关性。
- CIFAR10-SP 的 GIN 从 [s=0](../results/stage1/builds/cifar10-sp/s0/conversion.json) 到 [s=4](../results/stage1/builds/cifar10-sp/s4/conversion.json)，逐通道 T=4 误差增大，准确率损失却从 25.22 降到 19.98 个百分点。图和教师权重都变了，P3 只说明输出误差的变化。

## 误差定位

[三段误差](../results/stage1/figures/parts.png)按组合等权，13 个主组合 T=4 的截断、量化、时序均值分别为 0.06842、0.03571、0.08327。MNIST-SP GIN 的时序项为 0.20625，CIFAR10-SP GIN 的截断项 0.09545 略高于时序项 0.08936。差值是依次替换网络的增量，不能解释为独立因果效应。

[MNIST-SP](../results/stage1/by_degree/mnist-sp/gin.json) 和 [CIFAR10-SP](../results/stage1/by_degree/cifar10-sp/gin.json) 的入度 8 节点，第一块首个 ReLU 到第四块末个 ReLU 的逐通道相对误差分别从 0.020 到 0.624、0.047 到 0.682。后层误差大，不能仅靠入度解释。[独立 CPU 核验](../results/stage1/independent.json)按 6、8、10 直接划组，显式计算 GIN 的邻居和、BN 和膜电位。MNIST-SP 种子 41、校准种子 0 选 q=0.99，三组误差与 GPU 双精度相差不到 10⁻¹⁵。独立实现也复现了两份超限 GIN 的 T=1024 误差（绝对差小于 10⁻¹⁵），GIN+ 未独立复算。

## 复现

沿用[阶段 0 环境](STAGE0.md)。训练和转换锁定 24fa496，DATA 指向已准备的图，TEACHERS 指向阶段 0 原件，OUT 为新建个人输出目录。先检查设备，单卡最多八个进程。调试只用种子 100 排除校准图后的 1,000 张训练图。建图以划分内序号为种子，验证集加 100000。随机组置换另加校准种子乘 1000000。校准索引以小端 int64 计算哈希。U6/U7 用各教师验证集前 64 张图。

```bash
export PYTHONPATH="$PWD/src" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
for mode in cache debug train validation; do
  python scripts/stage1_queue.py "$mode" "$DATA" "$OUT" "$TEACHERS" --card 0 || exit 1
done
```

在本分支最新代码运行下列命令。已有公开 JSON 时，只运行最后一行即可重建判定、汇总和四张图。

```bash
python scripts/report_stage1.py --export "$OUT"
python scripts/check_gin.py "$DATA" "$TEACHERS" > results/stage1/independent.json
python scripts/report_stage1.py
```

[精度曲线](../results/stage1/figures/accuracy.png) · [入度误差](../results/stage1/figures/degree.png) · [分组降幅](../results/stage1/figures/reduction.png)。未通过的判据保留。另见[首轮归因结果](STAGE1-ATTRIBUTION.md)。
