# 仓库结构

## 文档目录

```
GNNTOSNN/
├── README.md                  # 项目入口：一句话、当前阶段、文件导航
├── AGENTS.md                  # 所有 AI 的工作规则
├── CLAUDE.md / GEMINI.md      # 指向 AGENTS.md 的指针
├── docs/
│   ├── ROADMAP.md             # 系列路线图（拓扑 × 聚合方式）
│   ├── PROPOSAL.md            # 论文一方案（按版本升级，由 Claude 维护）
│   ├── INNOVATION.md          # 论文一创新点评估（findInnovation 模板）
│   ├── DISCUSSION.md          # 论文一 D1–D17 的讨论过程与决定（已全部拍板）
│   ├── reviews/               # 审阅意见，例如 gemini-review-paper1-v0.2.md
│   ├── research/              # 专题调研，含低步数转换、输出误差与直接训练 GIN
│   ├── literature-tree/       # 低步数转换与直接训练的文献树、检索记录
│   ├── archive/               # 已归档方案（dynamic-graph-v0.1/）
│   ├── PROGRESS.md            # 进度与交接
│   ├── STAGE0.md              # 阶段 0 环境、数据、小批量验证与参考值复现
│   ├── STAGE0-GINPLUS.md      # GIN+ 重训结果、复现诊断与三套数据的验证证据
│   ├── THIRD_PARTY.md         # 两个官方仓库的提交与许可
│   ├── DECISIONS.md           # 已定决策；文末是论文一冻结的判断标准
│   └── ARCHITECTURE.md        # 本文件
└── tasks/
    ├── 01-gemini-proposal-review.md   # 已完成
    ├── 02-codex-stage0.md             # 已完成
    ├── 03-codex-stage1.md             # 原始体检，判 G1
    ├── 03a-codex-stage1-attribution.md # 三方共识，归因与 C2 排错
    ├── 03b-codex-if-threshold.md       # 误差选阈值，仅用训练图
    ├── 03c-codex-pool-threshold.md     # 直接进入池化的激活处联合选阈值
    ├── 03d-codex-static-bias.md       # 锁定阈值后的逐层偏置诊断，仅用训练图
    ├── 03d-cpu-groups.md              # 校验 CPU 与原 GPU 组界的工程补遗
    ├── 03e-codex-receiver-timing.md   # 接收端发放时机单次诊断，首批已停止
    ├── 03f-codex-output-calibration.md # 类别分差与激活重建，首批未过
    ├── 03g-codex-signed-correction.md # 16 步有符号消融草案，待负责人决定
    ├── 04-codex-direct-training.md    # 当前任务：直接训练的对照组
    ├── 04a-codex-bn-check.md          # 首个脉冲前后 BN 的统计范围
    ├── 04b-codex-direct-integrity.md  # 正式计时、单次评测与教师参照
    └── 04c-codex-batch-throughput.md  # 独立测量合成图的 CPU 供图耗时
```

文档之间的流转：

```
PROPOSAL v1.1 + DECISIONS（判断标准已冻结）
      │
      ▼
tasks/   ──► Codex 写代码、跑实验（PR）──► Claude 审查并合并 ──► Gemini 独立复核 ──► 下一阶段的 tasks/
      ▲                                                                                  │
      └──── 关口没过：保留目标和原结果，定位差距、做对照、验证改进，再按原口径复核 ◄────┘
```

## 阶段 1

- [复现与结论](STAGE1.md)。图与划分在 `src/gnn2snn/stage1.py`，仿真和指标在 `convert/diagnosis.py`、`convert/measure.py`。
- `scripts/stage1_queue.py` 调用 `build_gin.py` 与 `stage1.py`。独立检查用 `check_gin.py`，公开结果由 `report_stage1.py` 汇总到 [results/stage1](../results/stage1/summary.md)。
- [任务 03a](../tasks/03a-codex-stage1-attribution.md)入口为 `scripts/attribution.py`，同目录的 `attribution_io.py` 和 `attribution_reference.py` 分别核验输入及独立复算。前向干预与指标在 `src/gnn2snn/convert/intervene.py` 和 `convert/attribution.py`。预先登记的判定由 `src/gnn2snn/attribution_gate.py` 执行，`scripts/report_attribution.py` 重建[报告](../results/stage1/attribution/summary.md)，[复核说明](STAGE1-ATTRIBUTION.md)列出数据范围与命令。
- [任务 03b](../tasks/03b-codex-if-threshold.md)用 `scripts/if_threshold.py` 执行训练图检查，`if_threshold_io.py` 核对旧表来源与新表哈希，`if_threshold_reference.py` 独立复算。选择器在 `src/gnn2snn/convert/if_threshold.py`。由 `src/gnn2snn/if_threshold_gate.py` 判定，`scripts/report_if_threshold.py` 重建[报告](../results/stage1/if-threshold/summary.md)。[复核说明](STAGE1-IF-THRESHOLD.md)列出适用范围和命令。
- [任务 03c](../tasks/03c-codex-pool-threshold.md)的四组联合选档在 `src/gnn2snn/convert/pool_search.py`，前向校准和池化误差在 `convert/pool_threshold.py`，三版强参照判定在 `src/gnn2snn/pool_threshold_gate.py`。入口为 `scripts/pool_threshold.py`，同目录 `pool_threshold_io.py` 核对锁表，`pool_threshold_reference.py` 做独立复算，`report_pool_threshold.py` 重建[报告](../results/stage1/pool-threshold/summary.md)。[复核说明](STAGE1-POOL-THRESHOLD.md)含运行时段和种子敏感性，事后复查用 [audit_pool_threshold.py](../scripts/audit_pool_threshold.py)。
- [任务 03d](../tasks/03d-codex-static-bias.md)的静态校正和只改变读出的对照在 [convert/static_bias.py](../src/gnn2snn/convert/static_bias.py)，六版逐通道强参照和主判定在 [static_bias_gate.py](../src/gnn2snn/static_bias_gate.py)。[执行入口](../scripts/static_bias.py)仅接受训练图，[锁表核验](../scripts/static_bias_io.py)保留 θ、逐层偏置和逐类平移的来源，[独立复算](../scripts/static_bias_reference.py)直接读取网络参数，[汇总程序](../scripts/report_static_bias.py)检查 33 版双精度对照和全部训练记录。[工程补遗](../tasks/03d-cpu-groups.md)限定跨设备边界检查。[独立算术核查](../scripts/audit_static_bias.py)由各轮原始 JSON 复算[教师与四轮对照](STAGE1-STATIC-BIAS.md)。
- [任务 03e](../tasks/03e-codex-receiver-timing.md)用[逐步因果前向](../src/gnn2snn/convert/receiver_timing.py)、[逐层读数](../src/gnn2snn/convert/receiver_metrics.py)、[直接读参数的独立实现](../scripts/receiver_reference.py)和[整数判据](../src/gnn2snn/receiver_gate.py)。[执行说明](STAGE1-RECEIVER.md)列出一次性队列、服务器锁表与离线复算方法。[差异复核](../scripts/receiver_evidence.py)和[结果汇总](../results/stage1/receiver-timing/summary.md)只读公开记录。
- [任务 03f](../tasks/03f-codex-output-calibration.md)先用[同规模合成计时](../scripts/output_cpu_estimate.py)确定 CPU 复核范围。[计时记录](../results/stage1/output-calibration/cpu-estimate.json)只包含合成环图的用时与估计，不代表精度结果。[执行说明](STAGE1-OUTPUT.md)串起[按步搜索](../src/gnn2snn/convert/output_search.py)、[独立按层复核](../scripts/output_reference.py)、[锁表与来源](../scripts/output_records.py)、[判定](../src/gnn2snn/output_gate.py)与[离线复算](../scripts/report_output.py)。[首批结果](../results/stage1/output-calibration/summary.md)未触发确认。
- [六轮事后复算](research/stage1-after-output.md)用[标准库脚本](../scripts/audit_stage1_choices.py)核对历轮择优范围、分组收益与发放偏差。[03g 草案](../tasks/03g-codex-signed-correction.md)只提议一项有符号消融，尚未授权。

## 直接训练的对照组

- [04i 训练图空间差异](../results/gin-spatial/summary.md)使用[来源表](../scripts/gin_spatial_sources.py)和[定点观测](../scripts/gin_spatial.py)。[单线程入口](../scripts/collect_gin_spatial.py)与[封存后复算](../scripts/report_gin_spatial.py)分离。[测试](../tests/test_gin_spatial.py)含时间反相、常量、有向边和评估状态核对。

- [04j](../tasks/04j-codex-gin-dose.md)比较普通和八步 GIN、GCN 的分支 dropout。[候选矩阵](../scripts/gin_dose.py)和[留出划分](../scripts/gin_dose_data.py)固定后，[调度程序](../scripts/run_gin_dose.py)按[合成预算](../scripts/gin_dose_budget.py)分配同卡任务。[训练和评估](../scripts/gin_dose_train.py)按阶段落盘。[证据复核](../scripts/gin_dose_audit.py)、[区间及判定](../scripts/gin_dose_stats.py)与[离线报告](../scripts/report_gin_dose.py)分开。测试分为[合成小图](../tests/test_gin_dose.py)和[两种极端选参下的封存记录](../tests/test_gin_dose_report.py)。[跨架构文献](research/gin-architecture-contrasts.md)单列静态图像和事件相机的证据。

- [GIN+ 节点激活前的归一化对照](GIN-TRANSFER.md)由 [gin_transfer.py](../scripts/gin_transfer.py)定义双方共同新增的 16 处归一化。[gin_transfer_run.py](../scripts/gin_transfer_run.py)独立登记、训练和封存，[分批启动器](../scripts/launch_gin_transfer.sh)保留每项退出状态。[离线报告](../scripts/report_gin_transfer.py)在两端封存后核对初值、十份原锚点与[十次新训练](../results/gin-transfer/summary.md)。
- [接力核算](GIN-RELAY-AUDIT.md)分为[服务器原件检查](../scripts/audit_gin_server.py)、[训练轨迹和曲线复算](../scripts/audit_gin_relay.py)以及[独立区间复算](../scripts/audit_gin_intervals.py)。[核验摘要](../results/gin-relay/summary.json)不含权重或原日志。[独立参考计算](../tests/test_gin_relay_forward.py)在合成图上比对全部 36 种配置的输出、BN 统计和参数梯度。
- [04h](../tasks/04h-codex-gin-noise.md)用[来源表](../scripts/gin_noise_sources.py)绑定既有文件。[服务器测量](../scripts/collect_gin_noise.py)调用[两处残差统计](../scripts/gin_noise.py)，只取 512 张训练图。[离线复算](../scripts/report_gin_noise.py)核查封存、分母和方向。[合成用例](../tests/test_gin_noise.py)穷举两层屏蔽，检查共享掩码、前向不变和篡改拒绝。

- [普通与脉冲 GIN 的成对比较](GIN-VERIFY.md)另存[独立结果](../results/gin-verify/)。04d 由 [gin_extension.py](../scripts/gin_extension.py) 补测历史八步强版。04e 用 [gin_study.py](../scripts/gin_study.py) 固定矩阵，[gin_inputs.py](../scripts/gin_inputs.py) 核对数据，[gin_fair.py](../scripts/gin_fair.py) 与 [gin_learn.py](../scripts/gin_learn.py) 训练和选参。训练入口不访问测试集。[封存与评测](../scripts/gin_assess.py)和[完整性检查](../scripts/gin_audit.py)独立执行。[统计](../scripts/gin_estimates.py)和[汇总](../scripts/report_gin_verify.py)可离线复算，不加载模型。
- [八步脉冲 GIN 机制对照](GIN-MECHANISM.md)由 [gin_mechanism.py](../scripts/gin_mechanism.py)定义干预，[gin_mech_run.py](../scripts/gin_mech_run.py)锁定和训练，[gin_mech_probe.py](../scripts/gin_mech_probe.py)在同一权重复测训练与验证。[单卡数值复核](../scripts/gin_mech_trace.py)及[固定次数复测](../scripts/gin_mech_repeat.py)独立归档。[来源和退出核验](../scripts/gin_mech_gate.py)与[带隔离项封存](../scripts/gin_mech_quarantine.py)保留一条失败记录。[同权重前向核验](../scripts/gin_mech_forward.py)只读另外 22 个通过核对的模型。离线[区间和判定](../scripts/gin_mech_stats.py)、[机制报告](../scripts/report_gin_mechanism.py)与[前向报告](../scripts/report_gin_forward.py)只读 JSON，汇总见[机制结果](../results/gin-mechanism/summary.md)和[前向结果](../results/gin-mechanism/forward.md)。[耗时预算](../scripts/gin_mech_budget.py)只用于训练前排程。

- [直接训练的脉冲 GIN 专题](research/direct-gin.md)复查优劣反转、任务特点与同类先例，附[文献树](literature-tree/literature-tree-v2.md)和[检索记录](literature-tree/literature/direct-gin-search.md)。[跨架构比较](research/gin-all-models.md)核对同一任务上其他架构的结果和适用范围。
- [任务 04c 工程测量](DIRECT-BATCH.md)用[合成图](../scripts/batch_packed.py)核对[批次和更新](../scripts/batch_parity.py)。[计时与复核](../scripts/batch_probe.py)只读写[合成结果](../results/direct/batch-synthetic.json)，不改变正式加载器。
- [复现与复查](DIRECT.md)。跨时间步网络在 `src/gnn2snn/direct_train/network.py`，调参与首次独占计时用 `scripts/direct.py`。
- `scripts/direct_export.py` 与 `src/gnn2snn/direct_train/records.py` 按记录核验 8 个组合，结果见[调参记录](../results/direct/tuning.json)与[计时对比](../results/direct/speed.json)。
- [八组冻结配置](../configs/direct/)由全部候选核验通过后导出。正式训练的 T=8 仅改变步数。
- [任务 04 正式入口](../scripts/direct_formal.py)配套[凭据与目录保护](../scripts/direct_guard.py)、[全部四位教师的参照](../scripts/direct_reference.py)和[汇总复核](../scripts/report_direct.py)，[命令与恢复边界](DIRECT.md)遵守 04b。[正式汇总](../results/direct/summary.md)对应 12 项独占计时和 32 次独立训练。
- [调参用时核算](../scripts/direct_usage.py)按卡取占用时段的并集，并单列按独占 IF 每轮速度折算的训练量。

## 代码目录（阶段 0）

```
src/gnn2snn/
├── stage0.py      # 正式训练护栏、原版首种子门槛与两批次 G0 汇总
├── graphs/        # 读数据、拼输入、统计核对
├── teachers/      # 要转换的网络：GCN、GIN、MoNet、GCN+、GIN+，以及 MLP 对照；训练入口
├── neurons/       # 单极性 IF，供 U7 使用
├── convert/       # U6 拆分与 U7 收敛检查，不含阶段 1 的方法
├── metrics/       # 冻结的输出误差
└── direct_train/  # SpikingJelly 计时原型和 network.py 跨时间步直接训练网络
configs/           # 每个数据集、网络一个 JSON，公共配方在 src/gnn2snn/config.py
requirements/      # Linux CUDA、Windows CPU、独立 DGL 参考环境锁定文件
scripts/           # prepare.py、train.py、smoke.py、teachers.py（D15 队列）、timing.py（独占计时）
                   # diagnose.py（对照）、paired_validation.py（逐图复核）、budget.py（预算）
tests/             # 单元测试、参考数据、verify_trained.py（权重与小图）、verify_d15.py（验证集对齐）
results/stage0/    # 原版 teachers/ 保留 64 份，diagnostics/ 单列仅看验证集的对照
└── d15/           # GIN+ 重训 12 份、独占计时、52 + 12 的汇总与权重复查
```

- 源码目录不要叫 `data/`、`datasets/`、`weights/`、`checkpoints/`、`runs/`、`logs/`、`tmp/`：`.gitignore` 会忽略任何一层的这些名字，代码会漏提交。
- 数据集、权重和断点放在服务器个人目录，不入库。中转数据核验后从本机删除，权重和断点不回传本机。
- 运行及复现命令见 [STAGE0.md](STAGE0.md)。全量统计在 [data_stats.json](../results/stage0/data_stats.json)。当前选用的 64 份教师见 [D15 汇总](../results/stage0/d15/summary.md)，[原版汇总](../results/stage0/summary.md)保留用于复核。
