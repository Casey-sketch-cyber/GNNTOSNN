# 普通 GIN 的跨架构比较 · 检索与复算记录

2026-12-24 UTC · 对应[比较正文](../../research/gin-all-models.md)和[专题文献树](../literature-tree-v2.md)。本次追问放开了模型类型。按相同任务名称找对手，再优先找同一团队按相同规则做的评估。本文只核对直接相关的正文、表格和补充材料，没有逐页通读全部论文或复现训练。

## 检索边界

- 从 GIN 原论文和 Errica 的独立评估出发，查早于或同期公开的研究，再查后续反例、相同评估下的重跑。检索包括神经网络、图核、手工统计加分类器、自监督学习和混合模型。视觉任务再开一层，允许使用原始像素。
- 用 IMDB-B、IMDB-BINARY、RDT-B、REDDIT-BINARY、REDDIT-5K、REDDIT-MULTI5K、RDT-M5K 等别名交叉核对，区分图分类与同名的帖子文本、情感分类、节点分类。5K 和 12K 分开。
- 代表检索式包括 `"REDDIT-MULTI-5K" graph classification kernels GIN random forest`、`"57.2" "RetGK" "WKPI" reddit5k GIN`、`before:2018-10-01 graph classification "REDDIT" 5K` 和 `GIN+ 69.592 GatedGCN+ 77.218`。查到候选后以原论文为准。仅是定向找反例，没有遍历所有数据集、方法、语种和未公开记录。
- 以平均准确率比较，统一成百分数。不根据标准差区间是否重叠下统计结论。没有原始配对预测和折索引时不新增显著性检验。原始输入、模型调参预算和划分不明处只谈“报告过”。

## 复算规则

1. [Xu 等最终版表 1](https://arxiv.org/pdf/1810.00826#page=10)按行解析 12 个模型在九项任务的均值和误差，保留未报告项。取 GIN-0 的均值减去该列其他方法的最大均值。主表排除 GIN-ε，另做包含它的复算。两种都得到 3 个正、2 个零、4 个负。PTC 有方法同为 64.6%，因有 66.6% 在前，不计并列第一。原表的粗体还允许与最佳 GNN 配对检验未区分的情况。[早期版表 1](https://arxiv.org/pdf/1810.00826v1#page=8)只复查 GIN 行及时间顺序，未混用两版对手分数。
2. [Errica 等第 5 节、表 3 和 4](https://arxiv.org/pdf/1912.09893#page=6)逐组计算其他方法的最高平均准确率。四项带原始节点属性的任务，GIN 在 NCI1 领先，在 D&D、PROTEINS 和 ENZYMES 落后。五项社会网络任务，不给度数时三项领先，给度数时四项领先。ECC 的 OOR 是未得到结果。两版输入各自比较，未将每个模型最有利的输入混排。
3. [Zhao 与 Wang 论文第 4.2 节](https://proceedings.neurips.cc/paper/2019/file/12780ea688a71dabc284b064add459a4-Paper.pdf#page=9)明确交代正文引用旧分，另按一致规则重跑 GIN 和 RetGK。正式[附件 ZIP](https://proceedings.neurips.cc/paper_files/paper/2019/file/12780ea688a71dabc284b064add459a4-Supplemental.zip)在内存中核读，第 6 页表 2 的 WKPI-kM、WKPI-kC 配第 7 页表 4 的重跑数据。表 3 是其他变体 deWKPI，未混用。第 7 页表 4 与[答辩表 1](https://proceedings.neurips.cc/paper/2019/file/12780ea688a71dabc284b064add459a4-AuthorFeedback.pdf)在这四行一致，属于同一份证据。IMDB-BINARY 的 WKPI-kC 正文 75.1，补表 75.4，两者均低于 GIN 重跑均值 75.6。答辩第 14–17 行另报扩展持续同调下 WKPI-kM 的 75.5、51.2、59.5、49.4（依次为 IMDB 二分类、三分类、Reddit 5K、12K）。正式附件表 2 对应为 70.7、46.4、59.1、47.4，表前文字也提到扩展持续同调。两处数值不同，未见逐行解释，故保留两个版本分别计算排名。
4. [Morris 等第 2 节与表 1](https://arxiv.org/pdf/2007.08663#page=3)的十次十折实验在训练折中留 10% 选参。原报告提供跨重复和跨全部运行的两种波动，正文只比均值。GIN-ε-JK 保留为扩展版本，未用作普通 GIN-ε 的成绩。第 4 页脚注 4 区分无节点标签时两类模型的度数输入。

## 其他来源的核对深度

| 任务或论文 | 已查内容 | 用途与限制 |
| --- | --- | --- |
| [Xu 等](https://arxiv.org/pdf/1810.00826#page=4)、[Tibo 等](https://jmlr.org/papers/volume21/18-811/18-811.pdf#page=30) | 前者第 3–5、7 节、脚注 2、附录 I，后者第 6.4 节 | 核对判别能力假设、输入特征、任务含义。链与星形、三棱柱与完全二部图均为自拟说明 |
| [Zhao 等，ICLR 2022](https://arxiv.org/pdf/2110.03753#page=8) | 图 1、第 6.1 节、表 1 | EXP 为 600 对模拟图，SR25 为 15 张强正则图。两项都在检验判别能力，未将拟合图结构和真实任务泛化混用 |
| [Castellana 等，iCGMM](https://proceedings.mlr.press/v162/castellana22a/castellana22a.pdf#page=7) | 第 5–7 页、表 2 | 同 Errica 的分层划分和评估流程，节点特征仅为度数。按原表倒数两行分别记录两个快速版本，原有监督模型分数为引用 |
| [Errica 与 Niepert，GSPN](https://proceedings.iclr.cc/paper_files/paper/2024/file/6be46e85b1e3ff727c107f2673ce8027-Paper-Conference.pdf#page=9) | 第 5–6 节，尤其第 8 页评估设置和第 9 页表 3 及结论 | 引用前两篇旧结果，另测无监督表示加 DeepSets 及监督版本。IMDB 两项未报告 |
| [OpenGLT v3](https://arxiv.org/pdf/2501.00773#page=8) | [版本日期](https://arxiv.org/abs/2501.00773)、第 4 节和表 4 | 预印本自述统一划分、硬件和调参预算。按列名与 Acc 行读四个社会网络任务，取有成绩列的最大值，忽略 OOM。未用 F1 代替准确率，也未验证代码是否与论文逐项一致 |
| [RetGK](https://arxiv.org/pdf/1809.02670#page=7)、[LDP 初稿](https://arxiv.org/pdf/1811.03508v1#page=7)、[后版](https://arxiv.org/pdf/1811.03508#page=7) | RetGK 第 6.2 节与表 1，LDP 实验设置、表 2、3 | 前者 RetGK-I 为 92.6，括号里的 0.3 是标准误。后者两版 IMDB 二分类均为 75.4。均有重复十折，非原论文逐折对打 |
| [GNTK](https://arxiv.org/pdf/1905.13192#page=9)、[AgentNet](https://arxiv.org/pdf/2206.11010#page=9) | GNTK 表 1，AgentNet 表 2 与[附录 D.2](https://arxiv.org/pdf/2206.11010#page=27) | 各自用于 IMDB、Reddit 二分类的独立反例。不能把引用的 75.1、92.4 算作两次新复现 |
| [SpeGCL](https://arxiv.org/pdf/2410.10365#page=7)、[OEPG](https://proceedings.mlr.press/v162/yang22d/yang22d.pdf#page=6) | 前者第 6–7 页及表 III，后者第 6–7 页及表 1 | 前者为图表示加 SVM 的预印本，未核实逐折索引。后者自监督实验以三层、宽 32 的 GIN 为编码器，预训练使用全体无标签数据 |
| [Dwivedi 等](https://arxiv.org/pdf/2003.00982#page=23)、[Luo 等](https://raw.githubusercontent.com/mlresearch/v267/main/assets/luo25h/luo25h.pdf#page=7)、[He 等](https://arxiv.org/pdf/1512.03385#page=7) | 分别核对表 7、表 5、表 6 与设置 | 两种超像素图和像素任务分开。ResNet-110 的平均准确率按 100 减五次平均错误率计算，没有选单次最好值 |
| [直接训练记录](../../../results/direct/summary.md)、[此前分析](../../research/direct-gin.md) | 彩色两档 GIN 汇总和种子数 | 数字来自同一批已归档结果。没有用额外测试集评估，也没有改变任何验收标准 |

未能确认的部分包括跨论文逐折样本是否相同，各模型在完全相同预算下的排序，以及原版 GIN 还有没有在其他任务保持第一。这些问题均不从检索缺项推导否定结论。
