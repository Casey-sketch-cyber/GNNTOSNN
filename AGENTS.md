# AGENTS.md：给所有 AI 助手的项目说明

> Codex、Cursor、Claude、Gemini、Grok 等所有 AI 工具在本项目工作前，必须先读完本文件。

## 项目概述

本项目研究**视觉图神经网络的免训练 ANN→SNN 转换**：已发表工作中未见视觉数据上的 GNN 转换。系列按“图怎么连”从易到难推进（`docs/ROADMAP.md`）。

**当前在做论文一**：固定拓扑 + 加权求和（A 类）的视觉 GNN，即 GCN、GIN、MoNet，数据是超像素图像分类（`docs/PROPOSAL.md`）。论文一是开创性工作，不预设具体期刊。

方案现在是 v1.1。阶段 0 已通过关口 G0（2026-12-23）。阶段 1 [体检](results/stage1/summary.md)已完成，G1、C2、P1 未通过。[直接训练](results/direct/summary.md)已完成 32 次。现在只按负责人单次授权和[任务 03g](tasks/03g-codex-signed-correction.md)做 16 步有符号纠错消融，先完成三方审查。教师固定用 [52 份原版和 12 份 D15 的汇总](results/stage0/d15/summary.md)里的 64 份，不重训；历史结果保留原位。

相关仓库：
- 文献与讲解：[Casey-sketch-cyber/gnn2gsnn](https://github.com/Casey-sketch-cyber/gnn2gsnn)，其中文献树 v2 是本方案的依据；
- 旧的实验与稿件：[ZtL-sysu/gnn2snn](https://github.com/ZtL-sysu/gnn2snn)、[ZtL-sysu/gnn2snn-v2](https://github.com/ZtL-sysu/gnn2snn-v2)，是引文图上的工作，不是本课题。

## 技术栈

- Python 3.11+、PyTorch、PyTorch Geometric；直接训练的脉冲网络用 SpikingJelly（D4、D13）。具体版本以阶段 0 的锁定文件为准。
- 按负责人要求使用 [ServerConfig](https://github.com/Casey-sketch-cyber/ServerConfig) 对应的实验室服务器，单次实验用一张卡。设备型号按实测记录。方案中的 A6000 预算仅供参考。

## 环境与命令

- 详细流程、数据与验证范围见 [阶段 0 复现说明](docs/STAGE0.md)。在本仓库根目录和个人 Python 3.12 环境执行，训练前按 ServerConfig 复核身份、挂载、额度和 GPU 占用。
- Linux 安装用 `python -m pip install -r requirements/linux-cu128.lock`，再运行 `python -m pip check`。Windows CPU 锁定文件和 DGL 参考环境另见复现说明。
- Linux 下设置 `export PYTHONPATH="$PWD/src"`，将 `GNN2SNN_DATA` 和 `CACHE` 指向个人数据及缓存目录。运行 `python scripts/prepare.py --data "$GNN2SNN_DATA" --archives "$CACHE/archives" --download --output "$CACHE/data_stats.json"`。已有四个归档时可省略 `--download`。
- 测试用 `python -m pytest -q`。未设置 `GNN2SNN_DATA` 时跳过 U1 的四次全量重算。小批量验证用 `python scripts/smoke.py --data "$GNN2SNN_DATA" --output "$OUT" --device cpu`，其中 `OUT` 是新的仓库外目录。GPU 版本按复现说明选卡。
- 教师的完整训练已经结束，不要再跑：原版 64 次锁定提交 `0c695b5`，三套 GIN+ 按 D15 重训的 12 次锁定 `14e6e3f`。每个设置的测试集都已评过，不能重评。
- 提交文档前人工检查：
  - 链接能打开；
  - 表格能正常显示；
  - 事实带出处；
  - 没有空字段被悄悄删掉。

## 目录结构

- `docs/ROADMAP.md`：系列路线图（按拓扑 × 聚合方式拆成多篇论文）。
- `docs/PROPOSAL.md`：当前论文（论文一）的方案，按版本升级。
- `docs/INNOVATION.md`：论文一的创新点评估。
- `docs/DISCUSSION.md`：论文一 D1–D17 的讨论过程与决定（已全部拍板）。
- `docs/archive/`：已归档的方案（动态图方向 v0.1），当前不执行。
- `docs/reviews/`：审阅意见，一个审阅者一个版本一个文件。
- `docs/PROGRESS.md`、`docs/DECISIONS.md`、`docs/ARCHITECTURE.md`：进度、决策（文末是冻结的判断标准）、结构。
- `tasks/`：任务说明，每个任务一个文件。
- `src/`、`tests/`、`configs/`、`scripts/`、`results/`：代码、测试、配置、脚本、结果 JSON，由阶段 0 建立（数据集与权重不入库）。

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

## 实验规范

- 每次运行记录：提交号、配置、随机种子、教师权重的哈希。
- 校准与开发只用训练集里固定种子抽出的子集；测试集在配置冻结后每个设置只跑一次。
- 判据阈值已冻结在 `docs/DECISIONS.md` 文末，不看结果改数值；确需修改时新增一条，写明原因和当时已看到哪些结果。
- 没达到目标时继续攻关，不降目标、不删组合、不改口径（方案 §12.3，负责人 2026-12-22 的要求）。
- 权重和断点只放服务器，不回传本机。GPU 上重训得不到相同的权重，不要删。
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
9. **思考档位**：本项目的每次 AI 调用都使用所选模型当前可用的最高思考档。发起任务、切换模型或委派子任务时，调用方要按该模型的可选档位显式设置并核对，不能假设子任务会继承。平台不支持调档或无法核实时，如实说明限制。已经启动的实验继续运行，无需为调档重跑。
10. **遇到实验卡点时**：Codex、Claude、Gemini 各自核对证据，提出可验证的解释，再交换意见、回应分歧。三方明确同意后，先把共同方案写进 `tasks/` 并锁定版本，再由 Codex 执行。记录依据、对照、数据范围、成功标准、失败处理和谁复核。保留原始结果和冻结判据。新问题或新假设重复这个流程，不能把沉默或单方意见当成共识。已批准且不受影响的实验可继续。

## 当前注意事项

- 论文一按阶段推进，每个阶段结束先过关口（方案 §12.2）再往下走。现在只做任务 03（含 [03a](tasks/03a-codex-stage1-attribution.md)、[03b](tasks/03b-codex-if-threshold.md)、[03c](tasks/03c-codex-pool-threshold.md)、[03d](tasks/03d-codex-static-bias.md)、[03e](tasks/03e-codex-receiver-timing.md)、[03f](tasks/03f-codex-output-calibration.md)、[03g](tasks/03g-codex-signed-correction.md)）。已完成的 04 不重跑。03g 为一次特殊授权，不改 D12 或 G1，不要提前做阶段 2 的方法和阶段 3 的基线。
- 任务 03 的口径在看到结果之前就写定了。觉得不合理，先在 PR 里提，不要自己改。
- `.gitignore` 会忽略任何一层叫 `data/`、`datasets/`、`weights/`、`checkpoints/`、`runs/`、`logs/`、`tmp/` 的目录，源码目录不要用这些名字。
- `docs/archive/` 里的动态图方案只作参考，不要按它干活。
