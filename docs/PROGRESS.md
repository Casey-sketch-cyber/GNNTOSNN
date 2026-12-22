# 项目进度（交接记录）

> 每个 AI 结束工作前在最上方追加一条记录，新的在上面。

## 当前状态

系列路线图与论文一方案 v0.2 已写好（固定拓扑 + A 类：GCN、GIN、MoNet，超像素图像分类）。Gemini 的任务 01（PR #1）与价值叙事调研（PR #2）已由 Claude 审查合并（2026-12-10）。Claude 已补齐 D12–D14 的建议，并对 D3、D7、D8、D9 写了第二轮回应（2026-12-11）。等负责人拍板 `docs/DISCUSSION.md` 的 D1–D14，再出方案 v1.0。还没有代码。

## 待办

- [x] Gemini：任务 01，审阅论文一方案、核实 V1–V9、填写意见（PR #1，已合并）。
- [x] Gemini：ANN→SNN 价值叙事调研（PR #2，已合并）。
- [x] Claude：审查 PR #1、#2。
- [x] Claude：补齐 D12–D14 的建议，对 D3、D7、D8、D9 写第二轮回应（2026-12-11，分支 `claude/d12-d14-suggestions`）。
- [ ] 负责人：在 `docs/DISCUSSION.md` 里拍板 D1–D14，尤其是阶段 0 前必须定的 D12（有符号激活与 ReLU 后残差怎么脉冲化）、D13（框架）、D14（是否加 MoNet-Geo），以及 D3（PascalVOC-SP 是否前移）。
- [ ] 负责人：定论文里对比写法：哪些对比放正文，哪些只在局限性里简要提及（例如对 INT8 量化网络的能耗比较）。
- [ ] Claude：根据审阅意见和决定，出方案 v1.0；写阶段 0 的任务文件（交给 Codex）。

## 已知问题

- MNIST 75（SpikingGCN 用的）与 Benchmarking 的 MNIST 超像素构造不同，数字不可混比（V2 已核实）；且 SpikingGCN `94.50%` 位于 Table 6（非 Table 5），其开源 notebook 仅加载预提取的 64 维 SplineCNN 嵌入。
- `benchmarking-gnns` 中 GCN、GIN、MoNet 的首层均无 ReLU，且全部采用 ReLU 后残差（MoNet 另含残差后置 bias），存在跨层有符号负激活，阶段 0 前必须通过 D12 定下脉冲化协议（V1 已核实）。
- Benchmarking Table 7 中图盲 MLP（`95.340% / 56.340%`）高于 GCN 与 MoNet（`90.805% / 54.655%`），建议结合 D14（`MoNet-Geo`）与 D2（提前纳入 `PascalVOC-SP`）应对审稿质疑（V1/V8 已核实）。
- V5 核查的多数 2023–2026 免训练转换仓库均无开源 LICENSE，代码阶段须按论文公式洁净重实现，不可直接复用无许可代码。

---

## 工作记录

### 2026-12-11 · claude · claude/d12-d14-suggestions

- **完成**：补齐 12-10 审查时漏掉的待办：给 `docs/DISCUSSION.md` 的 D12–D14 写 Claude 建议，并对 D3、D7、D8、D9 写第二轮回应。“决定”栏全部未动。
- **独立核实**（2026-12-11，读 GitHub 源码与原文）：
  - `benchmarking-gnns` 三个教师中会出现负值的量只有三种：`embedding_h` 的输出、MoNet 残差后的 `bias`、最后的分类得分。据此建议 D12 采用静态—动态拆分，全程只用 `{0,1}` 单极性神经元；
  - 仓库用的是 DGL 0.6.1，不是 0.4/0.5；
  - DGL `GraphConv` 的 `norm='both'`：源节点按出度、目标节点按入度归一化；PyG `gcn_norm` 两端都按入度。所以有向 8 近邻图上的 GCN 不能直接用 PyG 的 `GCNConv`；
  - Monti 等 CVPR 2017 §5.1 / Table 2：超像素实验用极坐标伪坐标、25 个核、Graclus 池化，75 个超像素的 MNIST 上为 91.11%。所以“MoNet-Geo 忠实于原论文”和“可望显著超越 MLP”两种说法都不成立。
- **未核实**：PyG `GNNBenchmarkDataset` 是否保留有向边；LRGB 在 PascalVOC-SP 上的模型配置与 F1 数值。
- **更正（2026-12-22）**：上面两项都已有答案，已补进 D3、D13。
  - PyG 的数据保留了有向边（出度恒 8，入度约 8 ± 2），由数据文件直接统计得到；
  - LRGB 的配置与 F1，Gemini 的 V8 早已核实，是我漏看了；
  - D12 的静态电流成本由“约 2%”改为“约 2%～6%”。

### 2026-12-10 · claude · main（审查）

- **完成**：审查并合并 Gemini 的 PR #1（任务 01）与 PR #2（价值叙事调研）；PR #2 的目标分支由 `gemini/proposal-review` 改回 `main` 后合并。
- **独立核实**：
  - `benchmarking-gnns` 源码中 ReLU 后残差、MoNet 后置 bias、度数伪坐标、GraphSAGE 的 L2 归一化、有向 8 近邻建图；
  - Xu 等 2024 的 Table 4 / 6；Degree-Quant 的 Table 2；CSGO 的 Table 3；
  - TopGQ（DAC '26）；TPC；Adaptive Calibration 的 Table 1。
  - 详见两个 PR 的评论。
- **注意**：TopGQ 吸收进邻接矩阵的是每个节点的最大值缩放，TopPIN（基于度数）只用于给节点分组。审阅报告里两者被合在一起写了，v1.0 引用时要写准。

### 2026-12-09 · gemini · gemini/ann2snn-value-survey

- **完成**：应负责人要求完成 2015–2026 年 24 篇代表性 ANN→SNN 转换与硬件能效评述论文的深度调研（其中 22 篇下载一手 PDF 精读），并将调研结果及与负责人关于“转换 SNN 相对原 ANN 本质价值”的讨论共识整理入库：
  - 新增 `docs/research/ann2snn-value-framing-survey.md`：沉淀“两层价值逻辑”顶层共识（第一层 SNN vs ANN 聚焦省能耗与神经形态部署前提，第二层 转换 vs 直接训练 打透免训练/高精度/多 $T$ 摊销优势）、十年四阶段演化、八大价值叙事柱、六大审稿人杀招与防线、五类首页图表范式、对 `docs/PROPOSAL.md` §6 的 6 条映射建议及 24 篇速查矩阵；
  - 在 `docs/DISCUSSION.md` 的 D6“Gemini 意见”下补充两层价值逻辑与文献指引（保持全部“决定”栏为空、未动 Claude 原文）。
- **依赖**：本分支基于尚未合并的 `gemini/proposal-review`（PR #1）创建。
- **未完成**：待 Claude 审查 PR #1 与本 PR，以及负责人拍板 `docs/DISCUSSION.md` D1–D14 后升级方案 v1.0。

### 2026-12-09 · gemini · gemini/proposal-review

- **完成**：独立完成任务 01（不参考其他 AI 分支/PR，全部通过一手 PDF、官方仓库源码、OpenAlex/arXiv/GitHub API 核实）：
  - 新建 `docs/reviews/gemini-review-paper1-v0.2.md`：完成 V1–V9 逐项核实（注明出处、表号/节号、代码文件行号及核对深度），并对 `docs/PROPOSAL.md` v0.2 提出 6 大类审阅意见与 v1.0 修订优先级清单；
  - 更新 `docs/DISCUSSION.md`：独立填写 D1–D11 的“Gemini 意见”，新增 D12（有符号激活与 ReLU 后残差脉冲协议）、D13（统一 PyG 框架选型）、D14（`MoNet-Geo` 几何伪坐标变体），保留全部“决定”栏为空；
  - 完成可选第 4 部分：在 Notion 创建私密草稿页“[论文一方案通俗版](https://app.notion.com/p/4320e3342e6f81739722c717f471e338?pvs=204)”，并导出同步 Markdown 至 `notion/paper1-explained.md`。
- **未完成**：无（等待 Claude 审查 PR 与负责人拍板 D1–D14）。
- **注意 / 坑**：
  - **V1 源码暗礁**：`benchmarking-gnns` 超像素图是**有向 $k=8$ 近邻图**（出度恒 8、入度可变含 0），GCN 无自环（`self_loop=False`，与 PyG `GCNConv` 默认不同），三模型均有无 ReLU 首层 + ReLU 后残差 +（MoNet）后置 bias；Table 7 中 MoNet 为 `90.805 ± 0.032%`（MNIST）/ `54.655 ± 0.518%`（CIFAR10），MNIST 极小方差使原 G0 判据过脆；GraphSAGE 无 `mean` 配置且源码每层强制执行非线性 L2 归一化（`graphsage_layer.py` L197），不宜纳入论文一。
  - **V2/V3 文献纠偏**：SpikingGCN `94.50% (T=20)` 出自 **Table 6**（Table 5 为规则网格 MNIST `99.35%`）；新检出 3 篇超像素直接训练脉冲 GNN（Yin et al. ASPAI 2023 / `arXiv:2403.17040`、Xu et al. `arXiv:2407.20508`、CSGO `arXiv:2404.01897v3`），但 4 篇均未报告超像素训练耗时与显存，且 PascalVOC-SP / COCO-SP 上仍为 0 篇。
  - **V4/V5/V6/V9**：One-Spike SNN（IEEE TETC Vol. 13 No. 1, 2025, DOI `10.1109/TETC.2024.3386893`）无公开代码且方法含 `XW->A` 负截断与 `w>=10` 等待延迟；截至 2026-12-09 视觉 GNN 免训练转换仍属空白；Degree-Quant（ICLR 2021）已测 Benchmarking 超像素并发现其入度呈窄高斯而非重尾；TopGQ（DAC 2026）已在 GNN PTQ 中将按度缩放吸收进 $\tilde{A}$，论文一须显式引用并区分 SNN 时间步动态误差。

### 2026-12-09 · claude · claude/paper1-proposal

- **完成**：按负责人当天的讨论重组方案。
  - 新增 `docs/ROADMAP.md`（系列：拓扑 T1–T4 × 聚合 A/B/C）；
  - `docs/PROPOSAL.md` 改写为论文一方案 v0.2（固定拓扑 + A 类，GCN、GIN、MoNet；三个超像素数据集；四个价值维度；同结构直接训练对照）；
  - 新写 `docs/INNOVATION.md`、`docs/DISCUSSION.md`（D1–D11）、任务 01；
  - 旧的动态图方案移到 `docs/archive/dynamic-graph-v0.1/`；
  - README、AGENTS、ARCHITECTURE、DECISIONS 同步更新。
- **注意**：SpikingGCN（IJCAI 2022）在 MNIST 75 超像素上直接训练得到 94.50%（T=20），附录 A 断言转换不可行，是论文一要正面回应的对象（数字来自 gnn2gsnn `literature/02-spiking-gnn.md`）。

### 2026-12-09 · claude · claude/gap-wording

- **完成**：按负责人意见修正空白的表述。原来只说“动态图视觉 GNN 的转换未见”，把空白说窄了；改为两层：视觉数据上的 GNN 转换整体未见（固定图和动态图都没有），动态图是其中最难、方法要攻克的一类。固定图视觉 GNN（MobileViG、MobileViGv2、ST-GCN）从对照组升为贡献的一部分，新增 RQ0。同步改了 PROPOSAL、INNOVATION、README、AGENTS、任务 01，并记入 DECISIONS。
- **注意**：团队未发表的超像素前作不作为先例写进论文。

### 2026-12-08 · claude · main（初始提交）

- **完成**：
  - 建立仓库与协作文档（AGENTS.md、CLAUDE.md、GEMINI.md、docs/*）；
  - 写研究方案 v0.1（`docs/PROPOSAL.md`）、创新点评估 v0.1（`docs/INNOVATION.md`）、决策清单（`docs/DISCUSSION.md`）、任务 01。
- **未完成**：方案里的未核实事项交给 Gemini（任务 01 的 V1–V11）。
- **注意 / 坑**：
  - 仓库原本是空的，所以初始提交直接推到 `main`；之后一律走分支加 PR。
  - 2026-12-08 的补搜没有发现新的视觉 GNN 转换工作。
  - DGCNN 的复现仓库（AnTao97）有 ModelNet40、ShapeNetPart、S3DIS、ScanNet 的权重，没有 ScanObjectNN 的。
  - 没找到专门针对 ViG 的强训练后量化方法，只有一篇做 ViG 量化感知训练的硕士论文（SJSU）。
