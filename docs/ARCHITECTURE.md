# 仓库结构

## 现在（方案阶段）

```
GNNTOSNN/
├── README.md                  # 项目入口：一句话、当前阶段、文件导航
├── AGENTS.md                  # 所有 AI 的工作规则
├── CLAUDE.md / GEMINI.md      # 指向 AGENTS.md 的指针
├── docs/
│   ├── PROPOSAL.md            # 研究方案（按版本升级，由 Claude 维护）
│   ├── INNOVATION.md          # 创新点评估（findInnovation 模板）
│   ├── DISCUSSION.md          # 待定决策 D1–D12 与各方意见；“决定”栏由负责人填
│   ├── reviews/               # 审阅意见，例如 gemini-review-v0.1.md
│   ├── PROGRESS.md            # 进度与交接
│   ├── DECISIONS.md           # 已定决策
│   └── ARCHITECTURE.md        # 本文件
└── tasks/
    └── 01-gemini-proposal-review.md
```

文档之间的流转：

```
PROPOSAL v0.1 ──► Gemini 审阅（reviews/）+ 意见（DISCUSSION）──► 负责人拍板（DISCUSSION 的“决定”栏）
      ▲                                                                      │
      └─────────── Claude 出 v0.2 / v1.0，决定抄进 DECISIONS ◄────────────────┘
```

## 计划（代码阶段，待 D11 确认）

```
src/
├── teachers/      # 教师加载与 ANN 复现：ViG、Pyramid ViG、MobileViG(v2)、DGCNN、PointNet++、HD-GCN、GCN 超像素
├── neurons/       # IF、正负多阈值、差分输出等神经元
├── convert/       # 各转换方法：率编码、校准类、比较器类、有符号多阈值类，以及我们的方法
├── graph_ops/     # 图适配器 A0–A2：kNN、gather、有符号 max 的脉冲版本
├── metrics/       # 精度、结构指标（邻居重合、胜者一致、max 偏差、证书覆盖）、成本计数
└── interventions/ # 拓扑、胜者、数值三种替换
configs/           # 每个实验一个配置文件
results/           # 每次运行一个 JSON（含提交号、配置、种子、权重哈希）
```

数据集与权重放本地或网盘，不入库。
