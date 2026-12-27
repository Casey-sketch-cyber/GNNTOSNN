# 05b 计分后 · 只核查 PNA 的极值反传

三库普通模型研究已经结束。2026-12-27 UTC，已知 [c4cdd26 全部成绩](../results/reddit-gin/tables.md)、原规程判定和[独立复算](../results/reddit-gin/recheck.json)。R17 指出 PNA-D 三库入选时训练准确率只有 77.406%、48.894%、65.400%，没有触发原规则的受限标记。Codex 追查所用库源码时发现一种可能的错误。R18 中 Claude 与 Gemini 独立核对，均同意做本项不涉及训练的功能验证。不得据此改写直接训练结果，不能重新评估任何真实图。

## 证据与可证伪的预期

- [拟合回执](../results/reddit-gin/fitted.json)中的 Torch 运行版本为 2.10.0+cu128。已查该提交 [CUDA 第 189–227 行](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/cuda/SegmentReduce.cu#L189-L227)和 [CPU 第 240–276 行](https://github.com/pytorch/pytorch/blob/449b1768410104d3ed79d3bcfe4ba1d65c7f22c0/aten/src/ATen/native/SegmentReduce.cpp#L240-L276)。分段最小值与最大值并列时，源码先把整个上游梯度复制给每项，随后只对大于零的梯度做均分。[上游报告](https://github.com/pytorch/pytorch/issues/201633)提及其他发行版。它不能代替本次环境验证。
- 设一段有 k 个并列极值，每项一起增加 t，极值也恰好增加 t。因而传回这些输入的梯度和应等于上游值 g。若上述路径生效，负 g 时可能收到 k 倍，正 g、零 g、唯一极值正常。用 [amin](https://docs.pytorch.org/docs/2.10/generated/torch.amin.html) 与 [amax](https://docs.pytorch.org/docs/2.10/generated/torch.amax.html) 的均分实现、手算和中心差分交叉核查。两种设备都可能出错，不能只对比 CPU 与 GPU。
- [模型实现](../scripts/countgin/network.py)中只有 PNA 的 multi 经过此极值路径。[既有测试](../tests/test_countgin_fit.py)核对了 multi 的有限性和孤立点，梯度用输出之和，未单列并列极值负方向。仅有偏低分数不能定位原因。网络结构、尺度、网格、优化和早停也可能影响拟合。

## 核对范围与条件

[专用验证程序](../tests/countgin_extrema_probe.py)放在已锁定实现目录之外。三方核对本版后，仅增 05b-extrema-approved.json。该文件使用 stage=extrema、scope=synthetic-only、seed=5305，锁本提交、协议、实测结果版 c4cdd26、数据清单和拟合回执摘要。主控只在原实验室服务器预检通过的干净版本上执行。仅可读取公开的版本、数据清单和拟合环境元数据，禁止访问真实图、分折包、模型、逐图预测或打开任何历史留出。两张卡空闲时选一张可见，按拟合时的环境和确定性选项开启。新输出路径在仓库外。

```bash
set -euo pipefail
set -C
umask 077
export CUBLAS_WORKSPACE_CONFIG=:4096:8 CUDA_DEVICE_ORDER=PCI_BUS_ID
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD/scripts:$PWD/src:${PYTHONPATH:-}"
python -B tests/countgin_extrema_probe.py "$OUT"
```

在 51a0657 评审中，Claude 要求运行前检查双卡和完整日志，Gemini 要求把环境约束直接写入脚本。运行器另存标准输出、标准错误和退出码。脚本启动后检查六项环境设置，并在使用显卡之前调用[正式训练的 check_gpu](../scripts/countgin/schedule.py)，通过 nvidia-smi 查两张卡的资源和进程。报告保留六项配置和检查卡数。任一步失败即保留现场、停止复核，不自动重跑。

1. CPU、CUDA 各运行 float32 与 float64。包含空段、唯一极值、部分及全并列、k 取 1、2、3、4、64、3000，另一通道有 k+1 个并列值。试 −1、0、+1 三个上游值，核对梯度每一项、梯度和及整体平移，逐段求和另与直接求和核对。两列合记一条状态，k=1 时唯一极值只看第二列。
2. 手写四叶星图和孤立点。第一通道依次用唯一、部分并列、全并列，核对线性投影后实值。原版 multi 对比逐点独立计算、仅在本测试内按并列掩码均分的备用写法。核对前向、均值、标准差、极值、混合符号和三路度缩放，孤立点应为零。混合符号项自动核对两种参照，生产实现的该项仅记录，事后明确对照。对发送层共享权重、偏置核查反向导数。双精度另做步长 2⁻¹² 的中心差分。不同输入之间保持足够间隔，同值输入在扰动时一起移动。
3. 用原三层分类器和同一批随机初值，以单精度在 64 叶星图加一个孤立点上核对 PNA 原版与备用极值反传。GIN-D、均值-D 各自在四叶星图加一个孤立点上，与稠密邻接实现核对。使用评估模式、虚构的两类目标和交叉熵，仅计算梯度，记录首个线性层和整体梯度之差、梯度裁剪前的范数与裁剪后的差和余弦，不做参数更新。每个模型只与自身对照，不横向比范数。
4. 逐元素核对均用 rtol=atol=1e-5。对分段极值和星图，若符合守恒则记录 matches。若仅在负方向并列时变为 k 倍，记录 negative_tie_repeated。实训设备的 float32 原语和生产星图投影都失配，且独立参照、均分实现、双精度差分及其他对照通过，才能说在此环境复现了影响参数梯度的缺陷。整网中有无差别及大小另据实际记录陈述。若结果混杂、对照不符、核验失败，保存现场，三方另审。不能依据源码断言二进制必然复现。
5. 无论结果如何，原回执、统计代码、三库数表与 12 个对手的事前分母均不改。若复现，PNA 项不得作为架构优越性的依据。不能据此给出真实触发频率、准确率影响、修复后排名或把全部低分归因于该实现。其他两项主判据均不含 PNA，且名单内已有其他未达标对手。无新实图任务或脉冲实验。
