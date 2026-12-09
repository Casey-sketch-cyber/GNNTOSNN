# AGENTS.md：给所有 AI 助手的项目说明

> Codex、Cursor、Claude、Gemini、Grok 等所有 AI 工具在本项目工作前，必须先读完本文件。

## 项目概述

本项目研究**视觉图神经网络的免训练 ANN→SNN 转换**：第一次把现成的视觉 GNN 不改结构、不重训地转成低时间步脉冲网络，覆盖固定图（MobileViG、ST-GCN 等）和每层按特征重新选邻居的动态图（ViG、Pyramid ViG、DGCNN 等），重点攻克动态图。目标是顶会或顶刊。

现阶段只有研究方案和讨论文档（`docs/`），还没有代码。

相关仓库：
- 文献与讲解：[Casey-sketch-cyber/gnn2gsnn](https://github.com/Casey-sketch-cyber/gnn2gsnn)，其中文献树 v2 是本方案的依据；
- 旧的实验与稿件：[ZtL-sysu/gnn2snn](https://github.com/ZtL-sysu/gnn2snn)、[ZtL-sysu/gnn2snn-v2](https://github.com/ZtL-sysu/gnn2snn-v2)，是引文图上的工作，不是本课题。

## 技术栈

- 现阶段：Markdown 文档。
- 计划（待 D11 确认）：Python 3.10+、PyTorch、PyTorch Geometric、timm。实验在单张 RTX A6000 上运行。

## 环境与命令

- 安装依赖：暂无（代码阶段开始时补上）。
- 运行测试：暂无。提交文档前改为人工检查：
  - 链接能打开；
  - 表格能正常显示；
  - 事实带出处；
  - 没有空字段被悄悄删掉。

## 目录结构

- `docs/PROPOSAL.md`：研究方案，按版本升级。
- `docs/INNOVATION.md`：创新点评估。
- `docs/DISCUSSION.md`：待定决策与各方意见。
- `docs/reviews/`：审阅意见，一个审阅者一个版本一个文件。
- `docs/PROGRESS.md`、`docs/DECISIONS.md`、`docs/ARCHITECTURE.md`：进度、决策、结构。
- `tasks/`：任务说明，每个任务一个文件。
- 以后的 `src/`、`configs/`、`results/`：代码、配置、结果 JSON（数据集与权重不入库）。

## 内容规范

- 文档使用中文。
- **不编造**：论文、作者、发表处、数字都必须打开过出处；找不到写“未找到”或“未核实”。
- **标明核对深度**：读了全文、只读摘要，还是只见过引用。
- **数字带出处**：写明哪篇论文的哪张表或哪一节。
- **区分事实、判断、未知**。
- **不复制论文原文和图片**：用自己的话概括。
- 找创新点、判断新颖性时，遵守 [findInnovation 的 SKILL.md](https://github.com/Casey-sketch-cyber/findInnovation/blob/main/skills/research-innovation-points/SKILL.md)，用其 `templates/`。
- 写论文时，遵守 [paperwrite](https://github.com/Casey-sketch-cyber/paperwrite) 的方法。
- 论文的框架图、示意图用 PowerPoint 画，配色参照顶会论文，图上几乎不放文字和数字。

## 实验规范（代码阶段开始后生效）

- 每次运行记录：提交号、配置、随机种子、教师权重的哈希。
- 校准与开发只用训练集里固定种子抽出的子集；测试集在配置冻结后每个设置只跑一次。
- 判据阈值在阶段 1 开跑前写进 `docs/DECISIONS.md`，之后不改；要改就新增一条并写明原因。
- 论文里的每个数字都要能追溯到 `results/` 里的一个文件。

## 工作规则（所有 AI 必须遵守）

1. **开始前**：先读 `docs/PROGRESS.md`、`docs/ARCHITECTURE.md`、`docs/DECISIONS.md`，以及自己任务对应的 `tasks/` 文件。
2. **分支与合并**：
   - 每个任务新建分支 `<工具名>/<任务简述>`，例如 `gemini/proposal-review`；做完后推送并创建 PR，不能创建 PR 时只推送分支也可以。
   - **不要自己合并到 `main`，也不用等用户**：Claude 审查，通过就合并；没通过就在 PR 里留言，并在 `docs/PROGRESS.md` 的待办里登记原因。
   - 开工前先看有没有自己之前被退回的 PR，先把它改完。
   - 新任务依赖还没合并的分支时，从那个分支开新分支，并在 PR 说明里写明依赖。
   - 不要强制推送，不要改写已推送的历史。
3. **范围**：只改与当前任务相关的文件。别人的文件发现问题，写进自己的交付物（例如审阅文件），不要直接改。`docs/PROPOSAL.md` 只由 Claude 根据审阅意见升版本。
4. **决策**：`docs/DISCUSSION.md` 的“决定”一栏只由项目负责人填写。
5. **安全**：不要提交密钥、`.env`、数据集、模型权重、论文 PDF、AI 工具的缓存或对话记录。需要登录、授权或以负责人名义对外联系（例如给论文作者发邮件）时，停下来让负责人本人操作。
6. **验证**：提交前按“环境与命令”检查。
7. **结束时**：更新 `docs/PROGRESS.md`（做了什么、没做完什么、遇到的坑）；重要取舍写进 `docs/DECISIONS.md`。
8. **沟通**：始终用中文回复用户。

## 当前注意事项

- 方案处于 v0.1 讨论阶段；在负责人拍板 D1–D12、方案升到 v1.0 之前，不要开始写实验代码。
