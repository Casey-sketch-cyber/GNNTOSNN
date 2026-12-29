# 05c · 如何复核这次 GIN 实验

有两个独立的问题。[A 的复现协议](../../tasks/05c-gin-author.md)核对作者公布的十折验证峰值。[B 的排名协议](../../tasks/05c-race.md)比较各模型调好参数后，在各自没有参与选参的外折上谁更准。A 的成绩和 B 的成绩分列。两者使用同一作者归档，05b 也已经使用过同名图库，因此 B 是已知数据上的新协议检验，不能声称得到了全新外部样本。

## 从哪份资料核对

| 内容 | 记录与实现 |
|---|---|
| 任务、模型和论文数字 | Xu 等 [第 7 节](https://arxiv.org/pdf/1810.00826#page=9)、[表 1 及下方讨论](https://arxiv.org/pdf/1810.00826#page=10)、附录 I。核读这些段落和作者的训练路径，没有当年的逐折结果 |
| 作者的输入和程序版本 | [来源、Git 对象号、文件摘要](../../configs/gin-author/source.json)、[作者 README](https://github.com/weihua916/powerful-gnns/blob/9a2ce8ac3e99278307093a464a95caf0fb04b602/README.md)、[原始数据核对](intake.json) |
| 模型是否和作者相符 | [验收修订和失败项](../../tasks/05c-parity.md)、[单步诊断](sparse-probe.json)、[替代验收](equivalence.json)、[拼批与原版前向](../../scripts/authorgin/exact.py)、[旧版训练语义](../../scripts/authorgin/legacy.py) |
| A 的选轮与不等分母 | [训练规则](../../tasks/05c-curves.md)、[共同轮次选择](../../tasks/05c-summary.md)、[边界检查](summary-test.json)、[整数核对](../../scripts/author_verify_a.py) |
| B 的分折与调优 | [分组依据](../../tasks/05c-partition.md)、[折与输入摘要](partition.json)、[全部配置](../../scripts/authorgin/recipes.py)、[拟合规则](../../tasks/05c-fit.md)和[重载规则](../../tasks/05c-fit-checks.md) |
| B 的推断与统计 | [外折输入和标签的分离](../../tasks/05c-score.md)、[计分实现](../../scripts/authorgin/statistics_b.py)、[独立程序](../../scripts/author_verify_b.py)、[复核范围](../../tasks/05c-recheck.md) |

## 实验边界

- `rb` 表示 Reddit 二分类，`r5` 表示 Reddit 五分类。作者归档中有 2,000 与 4,999 张图。五分类少于论文表头的 5,000，所有图都保留。[输入核对](intake.json)含节点、边、类别和孤立点统计。仅凭总数一致无法证明两次公开下载的全部样本和次序逐个相同。
- A 按作者公开代码和论文共同给出的设置恢复。作者未指定当年的 scikit-learn 版本，本轮用 [0.20.2 的按类别分折语义](https://github.com/scikit-learn/scikit-learn/blob/0.20.2/sklearn/model_selection/_split.py#L578-L624)。预设种子 0。BN 初始化、Adam 和轮前调度按旧版 PyTorch 源码处理。实际使用现代库运行，取消不影响训练的逐轮训练集评分。该选择和已知差异在[训练前登记](../../tasks/05c-gin-author.md)。
- 原始 GPU FP32 多步轨迹一致性检验未通过。合成图上，作者代码与自身重复运行也能出现超差。实图训练前先核对批输入的值、类型与次序，再在单线程 CPU FP32 和 GPU FP64 做四格短轨迹对照。两项均通过。GPU FP32 用于实际训练，同一种子也不保证逐位复现。短程核对不能解释两次研究之间的全部分差。
- A 的四格为批量 32、128 各配输出丢弃率 0、0.5。每格的每轮先计算十折等权平均，再取最早最高轮。禁止每折各挑最高轮再平均。四格内再按均值选配置，同分取先登记的。另列均值是否在论文印刷值 1 个百分点内、均值与两种标准差分别能否四舍六入五成双到相同的一位小数。这些都不能证明统计等效。
- B 将从常数初色开始的 0–5 轮 1-WL 联合签名相同的图放在同一折。十折各充当一次外测，结构冲突组保留。分折种子 5301。对第 i 折，下一折循环用作验证，剩余八折训练。每折独立选择。所有方法都来自相同单图的原始信息，允许不同的衍生特征、优化器、步数和参数量。
- 主角 `gin` 每折可从八格中选择，`original` 只从前四格中选择。在 B 里，两者都用 B 的分折、早停与选轮规则。若选择同一格，复用同三份复训和预测。原四格参考行只供对照，禁止根据外测成绩改换主角。筛选编号 5310，复训为 5311、5312、5313。每折分别求三份准确率的均值，不投票、不合并分数。经典模型每折给一个入选结果。
- 稳定性按每折“调优 GIN 减对手”的差值计算。每个对手的十折均差应为正，按训练重叠修正后的近似区间下界也应为正，各家还都必须通过训练诊断。完整判据与例外见[原协议](../../tasks/05c-gin-author.md)和[训练受限定义](../../tasks/05c-race.md)。区间未分开不能据此说两个模型等效，同一折的多次初始化不增加独立折数。

## 原服务器和版本

所有计算都在原实验室 Linux 服务器进行。原图、数据包、权重和逐图预测均留在服务器。模型从头训练，无教师、无预训练。没有重开 05a、05b 或视觉实验留出。复查环境时使用 [基础依赖](../../requirements/linux-cu128.lock)、[附加依赖](../../requirements/countgin.lock)、[运行库和二进制指纹](../../scripts/countgin/runtime.py)与[项目入口校验](../../scripts/authorgin/gate.py)。Python 3.12.16、PyTorch 2.10.0+cu128、scikit-learn 1.8.0。神经网络训练进程各自只见一张 NVIDIA RTX 6000D，使用 FP32，禁 TF32 和混合精度。图核、SVM 和 LightGBM 使用 CPU。正式调度父进程隐藏显卡。每进程单线程，MKL 使用 COMPATIBLE，cuBLAS 工作区为 `:4096:8`。

原有运行目录每个阶段只写一次。每份审批表的 `version` 对应该审批提交的父版本，追加审批表是审批提交的唯一变动。实际执行版本取收据的 `commit` 字段。核对版本链需要保留本分支 Git 历史。历史操作不能在原目录重放，也不能把带有时间与环境的审批摘要当作另一台机器新运行的许可。

| 步骤 | 审批与实际入口 |
|---|---|
| A 取两个原始成员 | [intake](../../tasks/05c-intake-approved.json) · [149f530](../../scripts/authorgin/intake.py) |
| A 训练并封存曲线 | [curves](../../tasks/05c-curves-approved.json) · [92904d3](../../scripts/authorgin/curves.py) |
| B 独立制作分组折 | [partition](../../tasks/05c-partition-approved.json) · [dd9f6f7](../../scripts/authorgin/partition.py) |
| B 启动全部拟合 | [fit](../../tasks/05c-fit-approved.json) · [efba4f8](../../scripts/authorgin/race.py) |
| A 汇总并独立复算 | [summary](../../tasks/05c-summary-approved.json) · [14716d9](../../scripts/author_summary.py) · [独立复算](../../scripts/author_verify_a.py) |
| B 原任务续跑 | [resume](../../tasks/05c-resume-approved.json) · [8e82785](../../scripts/author_resume.py) · [暂停检查](pause-check.json) · [恢复回执](resume.json) |
| B 无标签预测 | [predict](../../tasks/05c-predict-approved.json) · [3351a38](../../scripts/author_graphics.py) · [原推断器](../../scripts/authorgin/blind.py) · [设备读数](graphics.json) · [封存回执](predicted.json) |
| B 唯一计分 | [score](../../tasks/05c-score-approved.json) · [63e6d3d](../../scripts/authorgin/pair.py) · [独立程序](../../scripts/author_verify_b.py) · [复算回执](check-scored.json) |
| 匿名汇总 | [c1f2020](../../tasks/05c-release.md) · [生成程序](../../scripts/author_report.py) · [完整数表](tables.md) · [结论](summary.md) |

### 仅复核已交付文件

在原实验室服务器的干净 Linux 检出中，使用原 Python 环境。只需仓库中的匿名材料，无需设置训练目录。禁止再次运行真实预测、配对或训练。以下命令从仓库根目录执行，禁用字节码缓存和 GPU。

```bash
export CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset GNN2SNN_DATA
python -B -m unittest discover -s tests -p test_authorgin_release.py -v
```

[交付测试](../../tests/test_authorgin_release.py)核对[九份匿名记录](../../tasks/05c-release.md)与训练、预测、计分审批的一致性，检查[暂停](pause.md)和[恢复](resume.json)的衔接、资源检查与预测设备读数，用独立复算程序重建训练选择与配对统计。它在内存生成报告并核对输出，还会反转一份内存副本的排名，验证复算器能拒绝该错误。无需访问逐图样本、预测或权重。权限与现场行为只能通过当时的收据追溯。

- [拟合记录](fitted.json)与[训练复算](check-fitted.json)对应[二分类](trials-rb.json)和[五分类](trials-r5.json)的匿名训练轨迹。权重摘要供追溯，不能用于恢复权重。
- 真正执行的图形共存许可为 3351a38，原许可 7f66aa0 未使用。[资源检查说明](../../tasks/05c-predict-graphics.md)与[实际采样及外部波动](../../tasks/05c-score-ready.md)一并保留。原服务器的 `resume-8e82785f42.json` 和 `graphics-3351a38465-1798557304782145186.json` 在仓库分别记为 [resume.json](resume.json) 和 [graphics.json](graphics.json)，字节相同。
- [计分表](scored.json)中 `evaluated` 给出排序和区间，`counts` 是独立复算输入。每折包含 7 个参赛神经模型和 1 个参照各 3 行、4 个经典模型各 1 行，共 28 行。复用同一预测的参照不会增加样本量。
- 生成程序于原服务器的 `c1f202029bd324113b0fad12fc6cbae60004d29a` 读取匿名文件后退出码为 0。原始表格 SHA256 为 `1254779c0740a7a6c9609fcdbc8ade182839c8f13881386be082aff22b5d91bd`，交互图 SHA256 为 `2e9bfd94f3be53a5604ebed8f3070fe9236a7df8ec15425cde57714778727c40`。两者均已在传回时核验。

### 交付验收

2026-12-29 UTC，三方复核后在原实验室服务器的干净检出 `3f7bc49973cee791e6f980835cd8288f94091c6c` 完成上述命令。七项均执行并通过，跳过零项，退出码为 0。内存重建的表格和图与已登记版本一致，故意逆序的排名副本被拒绝。没有打开任何外测图、标签或预测包。检查 30 份文档中的本轮内容，共 315 个本地链接与 32 个表格或行组，没有缺失目标、列数不齐或空单元格。测试后复核工作树干净。

- 验收程序 SHA256 为 `4f093ff365e05e92e94a86b921d46af64ae0948e62601f4482c2ba6d569ee3b0`。
- 服务器验收日志 SHA256 为 `eb66499aa5808ff3badf8e44732f238883e8640017049b7bb05d38ab3a5c8085`。
