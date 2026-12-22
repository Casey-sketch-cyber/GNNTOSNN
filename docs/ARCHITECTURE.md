# 仓库结构

## 现在（方案阶段）

```
GNNTOSNN/
├── README.md                  # 项目入口：一句话、当前阶段、文件导航
├── AGENTS.md                  # 所有 AI 的工作规则
├── CLAUDE.md / GEMINI.md      # 指向 AGENTS.md 的指针
├── docs/
│   ├── ROADMAP.md             # 系列路线图（拓扑 × 聚合方式）
│   ├── PROPOSAL.md            # 论文一方案（按版本升级，由 Claude 维护）
│   ├── INNOVATION.md          # 论文一创新点评估（findInnovation 模板）
│   ├── DISCUSSION.md          # 论文一待定决策 D1–D17 与各方意见；“决定”栏由负责人填
│   ├── reviews/               # 审阅意见，例如 gemini-review-paper1-v0.2.md
│   ├── archive/               # 已归档方案（dynamic-graph-v0.1/）
│   ├── PROGRESS.md            # 进度与交接
│   ├── DECISIONS.md           # 已定决策
│   └── ARCHITECTURE.md        # 本文件
└── tasks/
    └── 01-gemini-proposal-review.md
```

文档之间的流转：

```
PROPOSAL v0.3 ──► Gemini 审阅（reviews/）+ 意见（DISCUSSION）──► 负责人拍板（DISCUSSION 的“决定”栏）
      ▲                                                                      │
      └─────────── Claude 出新版 / v1.0，决定抄进 DECISIONS ◄────────────────┘
```

## 计划（代码阶段，待 D11 确认）

```
src/
├── teachers/      # 教师训练与加载：GCN、GIN、MoNet（Benchmarking GNNs 设置）；GCN+、GIN+（GNN+ 设置，去掉边特征）；MLP 对照
├── neurons/       # IF、正负多阈值、差分输出等神经元
├── convert/       # 各转换方法：率编码、归一化、偏移、校准、One-Spike，以及我们的方法
├── graph_ops/     # 图聚合的脉冲版本（加权求和、度数归一化）
├── metrics/       # 精度、按度数分组的误差、逐层误差、成本计数（突触运算、发放率、能耗）
└── direct_train/  # 同结构直接训练的脉冲网络（价值维度 3 的对照）
configs/           # 每个实验一个配置文件
results/           # 每次运行一个 JSON（含提交号、配置、种子、权重哈希）
```

数据集与权重放本地或网盘，不入库。
