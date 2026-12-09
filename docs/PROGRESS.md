# 项目进度（交接记录）

> 每个 AI 结束工作前在最上方追加一条记录，新的在上面。

## 当前状态

系列路线图与论文一方案 v0.2 已写好（固定拓扑 + A 类：GCN、GIN、MoNet，超像素图像分类）。等 Gemini 审阅（任务 01）和负责人拍板 D1–D11。还没有代码。

## 待办

- [ ] Gemini：任务 01，审阅论文一方案、核实 V1–V9、填写 `docs/DISCUSSION.md` 的意见。
- [ ] 负责人：与 Gemini 讨论后，在 `docs/DISCUSSION.md` 里拍板 D1–D11。
- [ ] Claude：根据审阅意见和决定，出方案 v1.0；写阶段 0 的任务文件（交给 Codex）。

## 已知问题

- MNIST 75（SpikingGCN 用的）与 Benchmarking 的 MNIST 超像素构造不同，数字不可混比（V2）。
- MoNet 在 Benchmarking Table 7 的精度尚未记录（V1）。
- 直接训练的脉冲 GNN 在超像素数据上的结果目前只知道 SpikingGCN 一个（V3）。

---

## 工作记录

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
