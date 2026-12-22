# 项目进度（交接记录）

> 每个 AI 结束工作前在最上方追加一条记录，新的在上面。

## 当前状态

论文一方案 **v1.0 已定稿**（2026-12-22），D1–D17 全部拍板，判断标准已冻结在 `docs/DECISIONS.md` 文末。阶段 0 的代码、四套数据统计和单元测试（PR #5）已审查通过。任务 02 第二个 PR 正在训练。CIFAR10-SP 的 GIN+ 低于冻结下限，正在做验证集对照，G0 未通过。复现命令见 [STAGE0.md](STAGE0.md)。

**负责人 2026-12-22 补充的执行要求**（优先于旧版方案 §12.2、§12.3 的未达标处置和原来的本机备份安排）：

- 目标与判据不变。出现差距时先复核数据、实现和评价口径，再用受控实验区分原因、验证改进，保留所有结果。未达标就继续攻关，不靠降低目标、删掉困难组合或改写论文主张过关。被证伪的具体假设可以替换，新的假设仍要独立验证。
- 数据优先在服务器下载。必须中转时，核对服务器归档与固定哈希后清理本机中转文件。权重和断点只留在服务器个人目录，本机只接收结果、校验信息和代码。

## 待办

- [x] Gemini：任务 01，审阅论文一方案、核实 V1–V9、填写意见（PR #1，已合并）。
- [x] Gemini：ANN→SNN 价值叙事调研（PR #2，已合并）。
- [x] Claude：审查 PR #1、#2。
- [x] Claude：补齐 D12–D14 的建议，对 D3、D7、D8、D9 写第二轮回应（2026-12-11，分支 `claude/d12-d14-suggestions`）。
- [x] Claude：写方案 v0.3（v1.0 候选稿），新增 D15–D17（2026-12-22，分支 `claude/paper1-research-flow`）。
- [x] 负责人：拍板 D1–D17（2026-12-22，全部按推荐）。与 INT8 量化的能耗比较放正文表 4，也按默认定下。
- [x] Claude：方案升 v1.0，决定和冻结的数值抄进 `docs/DECISIONS.md`，写阶段 0 的任务文件（2026-12-22，分支 `claude/paper1-research-flow`）。
- [x] 负责人已把任务 02 交给 Codex，指定 ServerConfig 实验室服务器。当前仅在个人目录验证。
- [x] Codex 已完成任务 02 第一个 PR 的内容，分支 `codex/stage0-code` 依赖方案 PR #4。
- [x] Claude：审查代码 PR #5（2026-12-22，通过），任务 02 漏写的一处已更正。
- [x] 负责人：权重只保存在服务器，不回传本机，不发布到共享区。
- [ ] Codex：任务 02 第二个 PR——训练 64 个教师、计时、G0 验收（`codex/stage0-teachers`）。
- [ ] Gemini：阶段 0 结束后独立复核教师实现与精度。D15–D17 当时没有征求意见，如有异议也在这时提出。
- [ ] Gemini：更新 Notion 通俗版和 `notion/paper1-explained.md`（目前对应 v0.2）。
- [ ] Claude：按上述要求同步方案 §12.2、§12.3 和决策记录。G0 通过后，写阶段 1（体检）和直接训练的任务文件。

## 已知问题

- MNIST 75（SpikingGCN 用的）与 Benchmarking 的 MNIST 超像素构造不同，数字不可混比（V2 已核实）；且 SpikingGCN `94.50%` 位于 Table 6（非 Table 5），其开源 notebook 仅加载预提取的 64 维 SplineCNN 嵌入。
- `benchmarking-gnns` 中 GCN、GIN、MoNet 的首层均无 ReLU，且全部采用 ReLU 后残差（MoNet 另含残差后置 bias），存在跨层有符号负激活。D12 已定：静态—动态拆分，只用 0/1 脉冲。
- Benchmarking Table 7 中图盲 MLP（`95.340% / 56.340%`）高于 GCN 与 MoNet（`90.805% / 54.655%`），应对办法是加强档教师（D15）和 `PascalVOC-SP`（D3），不再考虑 `MoNet-Geo`（V1/V8 已核实）。
- V5 核查的多数 2023–2026 免训练转换仓库均无开源 LICENSE，代码阶段须按论文公式洁净重实现，不可直接复用无许可代码。
- GNN+ 的公开代码没有“不用边特征的 GIN”层，GIN+ 要自己实现，能不能复现到公开精度要看阶段 0（备选写法见 D15）。
- GNN+ 原作的读出头，每个隐藏层后面有一次 L2 归一化，参数量和配置文件里都看不出来。我们有意去掉（见 `docs/DECISIONS.md`），四个强档组合的精度可能因此与公开值有差别，诊断办法见任务 02 §10。

---

## 工作记录

### 2026-12-22 · Codex · 完成 GIN+ 的两组四种子对照

- 已核验 61/64 份正式记录。[CIFAR10-SP 的 GCN+](../results/stage0/teachers/cifar10-sp/gcn_plus/) 平均测试准确率 68.87%，通过。剩余三份均为 MNIST-SP 的 GCN+。
- [GIN+ 诊断](STAGE0-GINPLUS.md)仅在验证集比较。原版 69.39%，读出加 L2 为 69.58%，D15 邻居消息加 ReLU 为 70.11%。D15 备选在三个种子提高，一个下降，四份权重在固定合成小图的拆分与收敛复查中均达标。尚未用测试集评价备选。
- 原结果和下限不变。优先核验 D15 的预设备选。验证结果不替代 G0 的正式数字。
- 在上述验证数据已知后，另做一项固定训练预算的验证对照。只在训练时对包含偏置的分类得分做正比例缩放，保留原版推理结构。四种子结果单独记录，不参与正式核验。

### 2026-12-22 · Codex · 固定种子复查两种 GIN+ 改动

- 已核验 58 份正式结果。[MNIST-SP 的 GIN+](../results/stage0/teachers/mnist-sp/gin_plus/) 四种子均值 97.775%，[MNIST-75 的 GIN+](../results/stage0/teachers/mnist-75/gin_plus/) 为 98.47%。后者只报告，没有下限。
- [CIFAR10-SP 种子 0 的 L2 对照](../results/stage0/diagnostics/readout_l2/cifar10-sp/gin_plus/seed0.json)最佳验证准确率 68.94%，比原版高 0.16 个百分点。逐图复核，447 张从错变对，439 张从对变错。净增 8 张，单次对照不足以定因。
- 复核输入、边方向、层次顺序、池化、选轮、调度和初始化后，未发现计算与配方不符。按 D15 并行验证仅对邻居消息加 ReLU 的备选写法，两种对照都用原定四个种子。[配对脚本](../scripts/paired_validation.py)记录每个方向的变化，按图汇总，诊断不参与 G0。独立副本 100 项测试通过。

### 2026-12-22 · Codex · CIFAR10-SP 的 GIN+ 未达线，启动单因素诊断

- [四种子正式记录](../results/stage0/teachers/cifar10-sp/gin_plus/)的均值为 67.5275%，下限 67.696%，差 0.1685 个百分点。四次均保留。此时共完成 50 次正式训练，[PascalVOC-SP](../results/stage0/teachers/pascalvoc-sp/gcn_plus/) 的宏平均 F1 为 0.31625。
- 按任务 02 §10，先用种子 0 只恢复读出头 L2 归一化。独立的[诊断入口](../scripts/diagnose.py)只在训练集和验证集上运行，原种子 0 的最佳验证准确率为 68.78%。所有测试结果维持原样，G0 未通过。

### 2026-12-22 · Codex · 标准档和 MLP 的 40 次完整训练已核验

- 10 个组合各 4 个种子在固定提交完成。[正式记录](../results/stage0/teachers/)中的 8 个有下限的标准档和 MLP 组合均达线，MNIST-75 两项按原定口径只报告。服务器逐份比对断点和权重，未重评测试集。
- [CIFAR10-SP 的 GIN](../results/stage0/teachers/cifar10-sp/gin/) 波动较大。种子 95 首次降学习率在第 18 轮，其他三个在第 86、92、95 轮。按各轮验证损失重放，调度和停止均符合原配方。尚未证明提前降学习率是低分原因。保留全部种子。
- 标准 GCN 的 8 份选中权重在各自固定的 256 张训练图上与独立稀疏矩阵实现吻合。强档仍在训练，尚不能判定整体 G0。

### 2026-12-22 · Codex · 增加服务器原地核验和算力预算工具

- 新增 [verify_trained.py](../tests/verify_trained.py)，按配置和种子核对选轮、权重哈希和断点，并按 D12 在固定合成小图上复查已训练权重。另用 NumPy、SciPy 在两套 SP 各 256 张训练图上复算标准 GCN 首种子前向，未发现边方向、归一化或读出不一致。
- 新增 [budget.py](../scripts/budget.py)，区分独占计时、据实测外推的训练成本和沿用的评测上限。服务器独立副本 94 项测试通过，含四套全量重算。两条 TorchScript 弃用警告，另有一条关闭 GPU 后的固定内存提示。正式训练仍在原提交进行。

### 2026-12-22 · Codex · 核验服务器数据并落实负责人补充要求

- 服务器四份 ZIP 的 SHA-256 和项目固定值全部一致。确认 PascalVOC-SP 的本机中转包与服务器同哈希后已删除，并清除本机合成图单测留下的临时权重和断点。正式训练副本、数据和断点未动。
- 更新任务 02、复现说明和流程图。未达标的组合保留原目标、单独诊断，诊断实验只看训练集和验证集。按任务分工，方案与决策记录的同步交给 Claude。

### 2026-12-22 · Codex · 阶段 0 首批训练已启动

- 固定训练提交 `0c695b57189e743a52334c3b32369fbbf9796e5e`。本机 86 项通过、4 项全量重算跳过，服务器 90 项通过。启动时两张 RTX 6000D 各 8 个进程，已观察到轮末断点。
- 会话 `s0-teachers`，状态在个人输出根目录的 `status.json`。监测会话 `s0-watch` 每 10 分钟检查一次，遇拦截、异常、状态过期或结束写出 `watch.json` 后退出。恢复规则见 [阶段 0 说明](STAGE0.md)。
- 尚待核查首种子门槛、完成获准的后续种子、诊断未达标项、独占计时、生成汇总、在服务器核验权重。未进入阶段 1。

### 2026-12-22 · claude · 审查 PR #5（阶段 0 代码）

- **结论**：通过。代码忠实照任务 02 实现，没有发现需要返工的错误。
- **独立核对**（检查脚本没有入库）：
  - 测试重跑：服务器上 83 项全过，包括四套数据的全量重算；Windows CPU 上 79 项通过，4 项因没有整套数据而跳过；
  - 从重新拉取的两个官方仓库再生成一遍参考值，与入库的 JSON 逐位相同；
  - 训练过程也比了：标准档和 MLP 与官方网络同步训练 6 步，参数最多差 1e-5（官方内部用单精度算度数）；五个强档组合同步训练 12 步，含 dropout、裁剪、预热和加权损失，参数最多差 6e-10；标准档的初始化分布一致；
  - 故意把归一化或边的方向改错，U3 的误差从 2e-8 升到 0.1 以上，说明测试抓得住错误；
  - 服务器上 16 份小批量记录的权重哈希都对得上；没有提交密钥、服务器地址、数据或权重。
- **发现**：任务 02 漏写了 GNN+ 读出头里的 L2 归一化，是 Claude 写任务时的疏漏。关掉这一步后，本仓库的强档网络与官方整网逐位相同。决定不加回来，原因见 `docs/DECISIONS.md`。
- **改动**：更正任务 02、方案 §5、§6、§13、§15、§17；决策记录新增两行。目标和判断标准的数值没有改。
- **短测的速度**（各跑几百步，不是正式计时）：强档 GCN+ 在 MNIST-SP 上，单独占卡每轮约 49 秒，8 个进程共用一张卡时约 128 秒；标准档 8 个进程共用时每轮约 8～14 秒。
- **注意**：服务器当天连 GitHub 不稳定，传代码可以用 `git bundle`。

### 2026-12-22 · Codex · 阶段 0 代码、全量数据核对及 GPU 续跑验证

- 基于尚未合并的方案 PR #4 实现六类教师、16 个配置、训练及断点恢复。U6/U7 仅用于固定小图。未训练完整教师，未在真实测试集上评估网络，未做阶段 1。
- [全量数据统计](../results/stage0/data_stats.json) 由提交 `31ed697` 生成。MNIST-SP、CIFAR10-SP、MNIST-75 的入度范围分别为 0–18、0–19、2–40，与任务抽样略有差别。PascalVOC-SP 入度标准差为 1.2038，边对称。MNIST-75 坐标范围为 0–27，按任务除以 28，用种子 42 划验证集。
- 服务器全量测试在 `21a6efa` 上 83 项通过，另有两条 PyG 触发的 TorchScript 弃用警告。单张 RTX 6000D 上用 `b07140a` 核验 16 个组合，均从第一轮断点恢复并完成第二轮单批更新，逐一核验配置与权重哈希。CIFAR10-SP 的 GIN+ 另通过跨进程恢复测试。CPU 合成图的连续运行与续跑权重哈希相同。
- 试装的 PyTorch 2.16.0 缺少 PyG 2.8.1 使用的 `torch.jit.script`。实测锁定 PyTorch 2.10.0、PyG 2.8.1、SpikingJelly 2.1.0。官方 DGL 0.6.1 参考环境单独安装。服务器直接下载三个分类归档，PascalVOC-SP 经本机中转后核对了发布校验值。脚本现支持在服务器上自动切换到 LRGB 发布源，并验证同一份 SHA-256。
- 下一步等代码 PR 合并并确定正式存储位置，再按任务 02 §7–10 先检查各组合首个种子，随后完成其余种子、独占计时和 G0 汇总。小批量分数不能用于判断 G0。

### 2026-12-22 · claude · claude/paper1-research-flow（v1.0 定稿）

- **起因**：负责人回复“全部按推荐，授权 Claude 代填”。
- **完成**：
  - `docs/DISCUSSION.md`：代填 D1–D17 的“决定”栏，每条都注明是负责人授权代填；
  - `docs/PROPOSAL.md` 升 v1.0，改动见 §15。数值都没有改，只补清了原来没写明的计算口径，主要是：G1 用哪两个数据集，G2 的“最强基线”怎么取，MNIST-75 在 G0 里怎么算；
  - `docs/DECISIONS.md`：新增 10 行决策；文末新增“论文一冻结的判断标准”；
  - 新增 `tasks/02-codex-stage0.md`；
  - INNOVATION、README、AGENTS、ARCHITECTURE、GEMINI 同步到 v1.0。
- **核实**（2026-12-22，读两个官方仓库的源码和配置）：
  - 标准档和 MLP 的结构、训练设置、种子、取哪一轮的权重；CIFAR10 与 MNIST 的配置结构相同（D12 遗留的一项）；
  - 手算参数量：标准档和 MLP 的 8 个数与 Table 7 完全一致；强档加回边编码层后，5 个数与 GNN+ 论文完全一致；
  - 两个仓库都是 MIT 许可；PyG 的 PascalVOC-SP 与 GNN+ 用的是同一个版本（`edge_wt_region_boundary`）。
- **小检查**（随机权重的网络，不用数据，脚本没有入库）：静态—动态拆分在 GCN、GIN、MoNet、GCN+、GIN+ 上都精确；T 加大时脉冲网络收敛到原网络。任务 02 的单元测试容差据此设定。
- **没做**：没有写任何实验代码，也没有用真实数据跑转换。
- **注意 / 坑**：
  - `.gitignore` 会忽略任何一层叫 `data/`、`datasets/` 等的目录，源码目录不要用这些名字；
  - 标准档的公开精度是**最后一轮**的，强档是**验证集最好一轮**的，两档不能混用一种规则。

### 2026-12-22 · claude · claude/paper1-research-flow

- **完成**：应负责人要求设计论文一的完整研究流程。
  - `docs/PROPOSAL.md` 升到 v0.3：数据集、两档教师、四组对比对象、指标与统计规则、实验清单 E1–E7、消融 A1–A9、三档目标、关口 G0–G3、不达预期时怎么写、算力预算。改动一览见 §15；
  - `docs/DISCUSSION.md`：新增“拍板速览”表和 D15–D17，对 D3–D6、D8、D12–D14 补充回应。17 个“决定”栏全部留空；
  - `docs/INNOVATION.md` 升到 v0.3；README、AGENTS、ARCHITECTURE 同步版本号和决策编号。
- **依赖**：本分支基于尚未合并的 `claude/d12-d14-suggestions`（PR #3）。
- **核实**（2026-12-21～22）：
  - GNN+（arXiv 2502.09263）的 Table 5、6、8–11 与源码；Benchmarking GNNs 的 Table 7（精度与训练耗时）；Degree-Quant 的 Table 2；SGNNBench 的式 13 与 Table 11；
  - 下载 PyG 公开的 MNIST、CIFAR10、MNIST-75 数据文件，统计边数与入度（只做统计，未入库）；
  - 并发工作排查：检索范围内仍未见视觉 GNN 的免训练转换。
- **合成数据预检**：为了筛掉不行的设计，在本机临时目录用人造数字图跑了小检查，结果在方案附录 A。
  - 脚本没有入库，因为拍板前不写实验代码；这些数字不能当论文证据；
  - 有效：拆分、输出层校准、按入度分组的阈值；
  - 无效、已放弃：邻居错开初始膜电位、按度数公式缩放阈值、消息级校准。
- **未核实**：见方案 §17。最重要的一条是分组阈值在真实数据上是否有效。
- **注意 / 坑**：
  - 标准档 GCN 与强档 GCN+ 的归一化方式不同，不能共用一个函数（D13）；
  - GNN+ 在 PascalVOC-SP 上用的是 GELU，要换成 ReLU 重训；带边特征的版本不属于 A 类。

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
