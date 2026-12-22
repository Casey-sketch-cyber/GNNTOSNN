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
│   ├── archive/               # 已归档方案（dynamic-graph-v0.1/）
│   ├── PROGRESS.md            # 进度与交接
│   ├── DECISIONS.md           # 已定决策；文末是论文一冻结的判断标准
│   └── ARCHITECTURE.md        # 本文件
└── tasks/
    ├── 01-gemini-proposal-review.md   # 已完成
    └── 02-codex-stage0.md             # 当前任务
```

文档之间的流转：

```
PROPOSAL v1.0（已定稿）+ DECISIONS（判断标准已冻结）
      │
      ▼
tasks/02 ──► Codex 写代码、跑实验（PR）──► Claude 审查并合并 ──► Gemini 独立复核 ──► 下一阶段的 tasks/
      ▲                                                                                  │
      └──── 关口没过：Claude 按方案 §12.3 改计划，改动记进 DECISIONS，由负责人拍板 ◄────┘
```

## 代码目录（由阶段 0 建立）

```
src/gnn2snn/
├── graphs/        # 读数据、拼输入、统计核对
├── teachers/      # 要转换的网络：GCN、GIN、MoNet、GCN+、GIN+，以及 MLP 对照；训练入口
├── neurons/       # IF 神经元；消融用的三值神经元等
├── convert/       # 静态—动态拆分、我们的方法、现有转换方法
├── metrics/       # 掉点、输出误差、按入度分组的误差、发放率、运算量与能耗
└── direct_train/  # 同结构直接训练的脉冲网络
configs/           # 每个实验一个配置文件
scripts/           # 命令行入口、汇总脚本
tests/             # 单元测试和参考数据（存 JSON）
results/           # 每次运行一个 JSON（含提交号、配置、种子、权重哈希）
```

- 源码目录不要叫 `data/`、`datasets/`、`weights/`、`checkpoints/`、`runs/`、`logs/`、`tmp/`：`.gitignore` 会忽略任何一层的这些名字，代码会漏提交。
- 数据集与权重放本地或网盘，不入库。
