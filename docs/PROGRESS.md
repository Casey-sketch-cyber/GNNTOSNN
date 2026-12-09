# 项目进度（交接记录）

> 每个 AI 结束工作前在最上方追加一条记录，新的在上面。

## 当前状态

研究方案 v0.1 已写好，等 Gemini 审阅（任务 01）和负责人拍板 D1–D12。还没有代码。

## 待办

- [ ] Gemini：任务 01，审阅方案、核实 V1–V11、填写 `docs/DISCUSSION.md` 的意见。
- [ ] 负责人：在 `docs/DISCUSSION.md` 里拍板 D1–D12。
- [ ] 负责人：决定是否给 DCGS 作者发邮件，询问代码使用许可（仓库没有许可证）。
- [ ] Claude：根据审阅意见和决定，出方案 v0.2 / v1.0；写阶段 0 的任务文件（交给 Codex）。

## 已知问题

- ViG 的 COCO 检测权重是否公开未核实，影响 D4。
- 动态图上没有找到强的训练后量化基线，影响 D7。
- ICCV 2027、NeurIPS 2027 官方截稿日期都未公布。

---

## 工作记录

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
