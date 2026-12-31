# 04m 的核算方法

[任务与门槛](../../tasks/04m-gcn-spike-scale.md) · [审批和预检](../../tasks/04m-reviewed.json) · [本批回执](receipt.json) · [三方复核与测试](cross-review.json) · [结果解释](summary.md)

## 从现有结果验证

在原实验室服务器的独立干净检出中运行，使用项目锁定的 Python、PyTorch、PyG 与 SpikingJelly。当前目录为仓库根目录。此操作不训练、不载入图或已有模型、不打开原测试集。旧批次和本批次的逐图对错记录均已在库内。脚本仍会按原环境和种子构造未训练模型来核对最初的参数指纹。跨系统的初始化差异会导致校验失败。

```bash
export CUDA_VISIBLE_DEVICES=''
export PYTHONPATH="$PWD/src:$PWD/scripts"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B scripts/report_gcn_scale.py check
```

[报告程序](../../scripts/report_gcn_scale.py)先检查文件集和封存，再对照 [summary.json](summary.json) 和 [details.json](details.json)。单看主计算可在相同环境执行 `python -B scripts/gcn_scale_stats.py`，仅向标准输出打印 JSON。核算时不要调用训练、留出、诊断或导出入口。

## 证据如何对应

- 旧对照只来自 [04j 已封存记录](../gin-dose/records/seal.json)。[原筛选表](../gin-dose/records/panel.json)给出入选的参数，[独立复算程序](../../scripts/gcn_scale_verify.py)列出对应文件名。五组共 40 份，全部按随机编号 911–918 匹配。旧 10% IF 中三个编号的[续接](../../tasks/04j-recovery.md)仅影响描述项。
- 新训练的 [来源](records/origin.json)、[预检预算](records/budget.json)、[初值与数据登记](records/registration.json)先于训练。[冻结文件](records/frozen.json)固定 117 项，其中七组各八份训练与重载占 112 项。留出评估再增加冻结文件及各 56 份登记、位图，生成 [230 项封存清单](records/seal.json)。包含清单本身共 231 个文件。
- 例如编号 911 的零档缩放 IF 对应[训练](records/training/gcn-scale-st0-s911.json)、[重载](records/reload/gcn-scale-st0-s911.json)、[首次打开登记](records/opened/gcn-scale-st0-s911.json)和[得分位图](records/holdout/gcn-scale-st0-s911.json)。位图按小端位序存储，一位表示一张图分类是否正确，不含原图。每份 H 多答对一张相当于 0.02 个百分点。
- [主复算](../../scripts/gcn_scale_stats.py)先按同编号、同图取差，再对两个维度分别有放回抽样。[独立复算](../../scripts/gcn_scale_verify.py)改为逐字节拆位、按随机编号显式取行求和、排序插值分位数，并另算 Welch 区间和保护条件。两者用同一预定随机流，各 50,000 次、每批 128，检验数值实现的一致性。它们使用同一份数据，不能算两次独立实验。
- [训练子集诊断明细](diagnostics.json)由封存后在训练子集前 512 张上以评估模式观测产生，只含汇总量和留在原机的记录指纹。普通 ReLU 无上界，对应字段用 null。逐类别权重数据、偏置、权重文件、断点、输入图和原始进程日志只留服务器。
