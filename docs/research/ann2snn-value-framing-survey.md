# ANN→SNN 转换论文“价值叙事”深度调研与讨论纪要（2015–2026）

- **日期**：2026-12-09
- **整理**：Gemini（含与项目负责人关于“转换 SNN 相对原 ANN 本质价值”的共识纪要）
- **调研范围**：覆盖 2015–2026 年共 **24 篇**代表性文献（其中 **22 篇已下载并精读一手 PDF** 的摘要、引言、核心对比/成本/能效表与结论，**2 篇**仅核对 OpenAlex 元数据与引证，已在文末速查表中逐篇标明核对深度）。
- **用途**：为论文一方案（[`docs/PROPOSAL.md`](../PROPOSAL.md) §6）升级至 v1.0、以及后续引言写作与首页图表设计提供一手文献依据与避坑参考。
- **表述约定**：文中严格区分**【事实】**（经一手 PDF 或元数据核实）、**【判断】**（方法论提炼与写作策略建议）与**【未知】**（原论文未公开或未实测项）。

---

## 一、顶层共识（负责人与 Gemini 讨论纪要）：必须分清“两层价值逻辑”

在梳理完 24 篇文献并与负责人深入拆解后，我们形成一项关键共识：**很多 ANN→SNN 论文把“对原 ANN 的价值”和“对直接训练 SNN 的价值”混为一谈，导致论证经不起审稿人追问；做论文一必须先把这两层账彻底分开。**

### 第一层：转换 SNN vs 原 ANN —— 回答“为什么要转成脉冲？”

**【判断 + 事实】** 剥掉包装后，相对于手上已经训练好的原 ANN，**ANN→SNN 转换归根结底冲着一个核心诉求去：省能耗（在功耗受限的硬件上实现低功耗运行）。**

文献里主打的 4 张对 ANN 的牌，拆开看本质全都在为“省能耗 / 低功耗边缘部署”服务：
1. **稀疏加法（AC）替代稠密乘加（MAC）**：原 ANN 每步都是浮点乘加（Horowitz 2014 45nm：`FP32 MAC = 4.6 pJ`），SNN 靠稀疏事件触发累加（`FP32 AC = 0.9 pJ`），直接指向推理降耗；
2. **进驻无乘法器、毫瓦级神经形态芯片（TrueNorth、Loihi / Loihi 2、Speck、Tianjic、SpiNNaker）**：GPU/CPU 跑 ANN 功耗太高，边缘端（无人机、AR/VR、机器人、传感器端）放不下；神经形态芯片只吃脉冲不吃常规 ANN，转换是现有深度学习生态直通超低功耗硬件的入口；
3. **推理期弹性 $T$ / 首脉冲早出 / 按样本动态早退**（Rueckauer 2017；Li ICML 2021；AdaFire AAAI 2025）：简单样本少跑几步、紧迫场景调低 $T$，落脚点仍是省电（顺带降时延）；
4. **面向事件相机（DVS）与连续视频/事件流的跨帧增量计算**（Rueckauer 2017；LIF-Stream 2026.11）：静止区域不发脉冲、只算变化量，本质仍是省掉冗余计算的电耗（顺带带来微秒级异步响应）。

与此同时，**除省能耗之外的维度，转换 SNN 相对原 ANN 并不占便宜**：
- **精度**：原 ANN 就是天花板，转换只追求近无损逼近，几乎不可能系统性反超；
- **普通硬件速度**：在常规 GPU/CPU 上展开 $T$ 步，转换 SNN 反而更慢；
- **训练成本**：必须先有 ANN 才能转，所以“省训练成本”不是相对原 ANN 的优势。

并且，硬件批判派（Davidson & Furber 2021；Lemaire et al. 2022/2023；Dampfhoffer et al. 2022）还泼了**三盆冷水**：
1. **访存占大头**：同工艺数字芯片上，权重与膜电位 SRAM 读写远超算术能耗（Lemaire Table II 中访存占总能耗 **99.8%**）；若 $T$ 过大、脉冲过密，率编码 SNN 总能耗反而**输给**原 ANN；
2. **INT8 量化 ANN 夹击**：Horowitz (2014) 同表中 `INT8 MAC = 0.23–0.30 pJ` 低于 `FP32 AC = 0.9 pJ`，因此**只有把权重也低比特化（INT8 权重 SNN 加法 `0.03–0.10 pJ`）+ 压低 $T$ 与脉冲稀疏度**，才打得过 INT8 ANN；
3. **静态图局限**：静态单帧图尚未发挥出事件流异步增量计算的终极威力，必须把论文一明确放在**系列路线图（[`docs/ROADMAP.md`](../ROADMAP.md) T1→T4）的奠基位置**上讲清楚。

### 第二层：转换 SNN vs 直接训练 SNN —— 回答“既然要 SNN，为什么用转换而不是直接训练？”

**【判断 + 事实】** 一旦第一层“为了低功耗 / 神经形态部署而需要 SNN”的大前提成立，第二层才是 ANN→SNN 转换论文真正打出碾压优势的主战场——论文里最亮眼的 **精度不掉、分钟级免训练（省数百 GPU 小时）、零架构改动复用开源权重、一次转换多档 $T$ 弹性摊销**，打的全是这一层！

> **对论文一的定调结论**：两层账必须都立住——**第一层（对 ANN）** 诚实算清低 $T$ + 高稀疏 + 同位宽（FP32-vs-FP32 与 INT8-weight SNN vs INT8-QNN）的能效账并主动讨论访存与硬件入口；**第二层（对直接训练脉冲图网络）** 把精度上限、分钟级免训练成本、多 $T$ 摊销与复杂图（`PascalVOC-SP`）可扩展性打成绝对优势。

---

## 二、全景演化：十年来（2015–2026）顶会论文如何“换挡”讲价值？

**【事实 + 判断】** 2015 至 2026 年间，随着直接训练（STBP/BPTT/Spikformer）追赶以及大模型时代到来，ANN→SNN 转换的价值主张经历了四次明显换挡：

| 演化阶段 | 时代背景与对手压力 | 主打核心价值卖点 | 代表论文（已读一手 PDF） |
| --- | --- | --- | --- |
| **一、奠基期（2015–2019）** | 直接训练尚无法扩展到深网和大数据集 | **绕开不可微训练** + 继承深网 ANN 精度 + 事件驱动/首脉冲早出 | Rueckauer et al. (NIPS-W 2016 / Frontiers 2017)、Sengupta et al. (Frontiers 2019) |
| **二、低延迟与跨任务期（2020–2023）** | 直接训练将 $T$ 压到 4–6 步，反攻转换派“$T=2500$ 延迟高且不省电” | **把 $T$ 压到 2–16 步** + 极小样本快速校准（“免费午餐”）+ **突破图像分类进入检测/分割/3D 点云** | Spiking-YOLO (AAAI 2020)、SNN Calibration (ICML 2021)、QCFS (ICLR 2022)、Fast-SNN (TPAMI 2023)、Lan 3D (ICCV 2023) |
| **三、大模型与“真·免训练”分水岭（2024–2025）** | 直接训练 BPTT 显存 $O(T)$ 爆炸；连 QCFS/Fast-SNN 这类“改 ReLU 重训 ANN”路线也因耗时数百 GPU 小时遭批评 | **真·免训练（Training-Free / Inference-Scale）** + 零架构修改即插即用 + **复用开源预训练生态（ViT/LLM/TorchVision）** | SpikeZIP-TF (ICML 2024)、FTBC (ECCV 2024)、AdaFire (AAAI 2025 Oral)、Inference-Scale (CVPR 2025)、DCGS (ICML 2025)、FAS (arXiv 2025) |
| **四、编码与硬件对齐期（2026）** | 硬件派质疑率编码多步重复访存不省电、多阈值/非二值破坏硬件友好性 | **超越率编码**（差分/预测编码、按需发脉冲）+ **对齐硬件比特/移位原语** + **流式跨帧增量复用** | MBE Transformer (AAAI 2026)、LAS OPT-66B (AAAI 2026)、TPC (arXiv 2026.11)、PRIME (arXiv 2026.11)、LIF-Stream (arXiv 2026.11) |

---

## 三、顶会论文最常用的“八大价值叙事柱”（附一手出处与数字）

### 支柱 1：获取成本压倒性优势（Acquisition / Training Cost）——第一页杀器
**【事实】** 近年顶会直接把 GPU 小时、训练耗电（kWh）和样本需求摆上首页 Table 1 或专设实验节：
- **AdaFire（Wang et al., AAAI 2025 Oral, p. 1 Table 1）**：ImageNet VGG-16 四维对照——`QCFS` 需重训 **`742.51` GPU 小时**（$T=32$, `68.47%`, `77.41 mJ`）；`Fast-SNN` 需重训 **`484.45` GPU 小时**（$T=7$, `72.95%`, `16.93 mJ`）；`SNN Calibration` 免训练 `0.06` 小时（$T=32$, `62.14%`）；**`AdaFire` 免训练仅 `0.09` GPU 小时（5.4 分钟）**、平均 $T=5.72$、精度 **`73.46%`**、能耗 `22.47 mJ`（比需重训转换省 **5,000×–8,000×** 准备时间）。
- **SpikeZIP-TF（You et al., ICML 2024, Sec. 4.3 Table 7 p. 8）**：对比直接训练脉冲 Transformer——SST-2 上 `SpikeGPT (216M, DT)` 需 `4 GPU × 48.0 h = 57.6 kWh`（`88.76%`），`SpikeZIP-TF (355M, A2S)` 仅 `1 GPU × 1.03 h = 0.36 kWh`（**`93.79%`**，省 **160×** 训练能耗）；ImageNet 上 `SpikformerV2 (172.7M, DT)` 需 `8 GPU × 196.7 h = 472.08 kWh`（`81.10%`），`SpikeZIP-TF (304.3M, A2S)` 仅 `30.0 h = 108.00 kWh`（**`83.82%`**）。
- **Inference-Scale（Bu, Li, Yu, CVPR 2025, Fig. 1 p. 1 & Appendix G Table S5 p. 15）**：RTX 4090 上实测 ResNet-34 转换耗时——旧校准法 `ACP` 随 $T$ 从 `829.49 s`（$T=32$）飙升至 `7059.09 s`（$T=512$），该文实现 **与 $T$ 解耦的恒定 `92.73 s`**，主打“推理级复杂度 + 小样本子集 + 摆脱 GPU 反向传播”。
- **SNN Calibration（Li et al., ICML 2021, p. 1 Table 1）**：开创性用 5 维首页对比表定义“仅需 `1,000` 样本、几分钟完成的免费午餐”。

### 支柱 2：精度天花板与大模型可扩展性（Accuracy Ceiling & Scalability）
**【事实】** 转换派直指直接训练的替代梯度只是粗近似，在深网/大模型上会误导梯度方向（DCGS ICML 2025 p. 1 与 PRIME 2026 p. 3 均引 Gygax & Zenke 2024）：
- **SpikeZIP-TF（ICML 2024, Fig. 1 & Table 5–6）**：扩展至 `ViT-L (304.33M)` 达 **`83.82%`** ImageNet Top-1、`RoBERTa-L (355M)` 达 **`93.79%`** SST-2；
- **DCGS（Huang et al., ICML 2025, Table 2 p. 8）**：免训练转换 `EVA02-L (305.1M)` 在 **$T=4$** 达 **`89.72%`**（原 ANN `90.05%`，掉点仅 `0.33%`）；
- **LAS（Chen et al., AAAI 2026, Abstract & Sec. 2.2）**：免训练扩展至 **`OPT-66B`**（16 步近无损，WSC 反超原模型 2%），这是 BPTT 直接训练根本训不动的量级。

### 支柱 3：“真·免训练”与预训练生态即插即用（Training-Free & Plug-and-Play）
**【事实】** 2024–2026 顶会明确把 ANN→SNN 切割为两派（FTBC ECCV 2024 p. 3、AdaFire AAAI 2025 p. 2、Inference-Scale CVPR 2025 p. 1–2、DCGS ICML 2025 p. 2、MBE AAAI 2026 p. 2）：
- **Training-Dependent（依赖重训）**：如 QCFS、Fast-SNN、SpikeZIP-TF、FAS，需改激活函数并重训/QAT，既破坏原 ANN 精度与泛化，又无法直接消费开源权重；
- **Training-Free（真·免训练）**：零架构改动、零权重重训，直接消费 TorchVision / timm / HuggingFace 权重（例如 `Inference-Scale` CVPR 2025 §5.6 Table 3 直接把 TorchVision 现成权重零重训转出分割、检测与视频 SNN）。

### 支柱 4：推理期时间步弹性与按样本早退（Elastic Latency & Anytime Inference）
**【事实】**
- **Li et al.（ICML 2021, §1 p. 1）**：同一套转换权重可在推理期按场景自由调节 $T$ 权衡精度与延迟，无需为每个 $T$ 单独训练/存储模型；
- **Rueckauer et al.（2017, §1）**：输出层产生首个脉冲即可早出预测；
- **AdaFire（AAAI 2025 Oral, IAT p. 7 & Fig. 7）**：按每张图的输出熵动态早退，精度反升 `+1.1%` 同时提速 **`2.4×`**、能耗降 **`2.7×`**。

### 支柱 5：新模态/新任务的“破冰首创”三段式模板（First-in-Domain Pioneer Framing）
**【事实】** 四个在新领域首开 ANN→SNN 转换先河的代表作——**Spiking-YOLO (AAAI 2020, 719 cites，目标检测首篇)**、**Lan et al. (ICCV 2023，3D 点云首篇)**、**Spiking Diffusion Models (IEEE TAI 2024，扩散生成首探)**、**One-Spike SNN (IEEE TETC 2025，文本 GCN 首篇)**——共用一套极易过审的三段式结构：
1. **场景刚需 + 空白定位**：目标模态正迈向边缘/机器人/自动驾驶等低功耗场景，但现有转换全困在 2D 规则图像分类，该模态一片空白；
2. **“直接搬运失败”的诊断实证**（堵死“trivial 换数据集”质疑）：`Spiking-YOLO` Fig. 1 展示层归一化搬到检测直接崩盘（归因于回归高精度需求 + 通道极值欠激活 + LeakyReLU）；`Lan 2023` Fig. 1 展示 `SNN Calibration` 搬到 PointNet++ 转换率暴跌（归因于 3D 点云非结构化稀疏导致起振慢）；`LAS` Fig. 1 展示 OPT-7B 极端离群值压扁正常激活；
3. **模态专属病根修复**：针对诊断出的机理提出 1–2 个干净机制，同时立住“第一篇”与“方法非平凡”。

### 支柱 6：推理能效的 5 种常见算账口径（优缺点与审稿风险）

| 口径层级 | 具体算账方法 | 典型代表与出处（事实） | 优缺点与审稿风险（判断） |
| --- | --- | --- | --- |
| **层级 1：45nm 算术 SOP 比** | Horowitz (ISSCC 2014) FP32 `MAC=4.6 pJ`, `AC=0.9 pJ` | DCGS (ICML 2025 Eq. 35)、FAS (2025 App. I)、LAS (AAAI 2026 App. E)、SpikeZIP-TF (§4.4) | 社区通用语，横向好比；须如实计入首层静态 MAC 与模型内残留 MAC |
| **层级 2：同精度能耗（Iso-Accuracy）** | 报告达原 ANN `90%/95%` 精度所需总 SOP（`SOP90/SOP95`）或能耗-精度帕累托曲线 | QCFS (ICLR 2022 App. A.8 Table S5)、Inference-Scale (CVPR 2025 Table S4)、AdaFire (Fig. 6) | 极有说服力：只要所需 $T$ 够短，同精度总能耗即具优势 |
| **层级 3：硬件原语与比特传输成本** | 显式核算跨层比特传输带宽与位偏移/加法电路能耗 | PRIME (arXiv 2026.11 Abstract：`40.6%` FP32 传输比特、`13.4%` FP32 乘法能耗) | 正面回应硬件审稿人对多阈值/多步通信开销的质疑 |
| **层级 4：含片上 SRAM 访存的分析模型** | 把膜电位读写、权重读取、输入队列和寻址按 45nm SRAM（10/20/100 pJ）全算入 | Lemaire et al. (LNCS 2023 / `arXiv:2210.13107` Table II：含访存在 $T=2\text{--}5$ 仍省 `6.22×–8.19×`) | 极度加分，堵住“忽略访存”批评；前提是极低 $T$ 与极高稀疏度 |
| **层级 5：跨代硬件标杆折算（高危）** | 拿 2014 年 TrueNorth (`400 GFLOPS/W`) 或 ROLLS (`77 fJ/SOP`) 对比 V100 或 `12.5 pJ/FLOP` | Spiking-YOLO (Table 2：`280×`)、QCFS (App. A.8)、Inference-Scale (Table S4：`28×`) | **审稿高危项**：跨工艺/跨架构对比倍数虚高，**不建议作为论文一主论据** |

### 支柱 7：与整数量化（INT8/PTQ/QAT）的关系——从回避升级为“等价桥接 + 差异化互补”
**【事实】** `Fast-SNN (Hu et al., TPAMI 2023, Sec. 3.1 Fig. 2)` 证明 SNN 时间步离散化（$T=2^b-1$）与 ANN 空间 $b$-bit 均匀激活量化数学等价；`SpikeZIP-TF (ICML 2024, Table 4–6)` 在全表将 `ANN`、`QANN`、`DT-SNN`、`A2S-SNN` 四组并列。
**【判断】** 面对“为何不直接 INT8 量化”的追问，须靠 4 点回答：① 事件驱动稀疏跳零；② 神经形态芯片与事件传感器原生接口；③ 推理期弹性截断早退；④ 与权重量化正交（可叠加成 INT8 权重 SNN）。

### 支柱 8：主动论证“现役神经形态芯片兼容性”（Hardware-Friendliness Defense）
**【事实】**
- **AdaFire（AAAI 2025, p. 2）**：明确援引 **Intel Loihi 2** 与 **SynSense Speck** 对分级/突发脉冲的原生支持；
- **DCGS（ICML 2025, Sec. 4.3 p. 6–7）**：单列 `Hardware implementation of MT Neuron`，给出移位替代乘法的电路等价实现；
- **LIF-Stream（arXiv 2026.11, p. 2 & p. 7）**：反向以“无定制神经元、纯二值 `{0,1}` 开箱即用”作为硬件通用性卖点。

---

## 四、审稿人“灵魂拷问清单”与论文一标准防线

| # | 审稿人杀招 | 一手文献依据（事实） | 论文一必须提前布好的防线（判断） |
| --- | --- | --- | --- |
| **1** | **“只算 SOP 忽略访存，真上芯片率编码反而更费电！”** | Davidson & Furber (Frontiers 2021 Eq. 1–2)；Lemaire et al. (2022/2023 Table II：CIFAR-10 SNN 总能耗中访存占 **99.8%**，膜电位读写占大头) | 定性为“理论算术能耗”不冒充实测功耗；Discussion 主动引用两者讨论超像素图节点少（40–479 节点、膜电位可全驻片上 SRAM）与脉冲稀疏度；压低 $T \le 8\text{--}16$ 并报告每节点平均脉冲数 |
| **2** | **“FP32 加法 (0.9 pJ) 打不过 INT8 乘加 (0.23–0.30 pJ)！”** | Horowitz (ISSCC 2014 Fig. 1.1.9)；Davidson & Furber (2021 p. 3) | 强制报告**三参照体系**：FP32-SNN vs FP32-ANN、FP32-SNN vs INT8-QNN（照实报）、**INT8 权重 SNN (`0.03/0.10 pJ`) vs INT8-QNN (`0.23/0.30 pJ`)**，并以 `TopGQ` / `Degree-Quant` 作实测对手 |
| **3** | **“输入层或 MoNet 边权藏了浮点乘法，不算纯 SNN！”** | LAS (AAAI 2026 Sec. 2.2) 点名批评 ECMT/SpikedAttention 保留浮点运算；FAS (2025 App. I) 被迫声明仅比脉冲层 | 完全透明拆项：首层 `embedding_h` 按 1 次 MAC 计费；GCN 有向 8-NN 利用出度恒定与目标入度折入阈值实现纯 AC；MoNet 连续高斯边权按 $\lvert E \rvert K d$ 次 MAC 如实计费 |
| **4** | **“静态超像素图没体现 SNN 时间动态，转它干嘛？”** | Davidson & Furber (2021 §5)；SpikingGCN (IJCAI 2022) | 讲清三点：① 论文一是系列路线图 T1→T4（通往动态图/事件流图）的第一根桩子；② 静态图上“入度 × 邻居脉冲时间错开”已是静态 PTQ 不存在的时空动态误差；③ 展示单次转换多 $T$ 弹性早退 |
| **5** | **“直接训练脉冲图已有论文（SpikingGCN/Xu 2024/Yin 2023），转换强在哪？”** | V3 核查：4 篇均未报告训练耗时与显存，`Xu 2024` 在 CIFAR-10 上跌至 `51.75%`（比 ANN 掉 2.39 点），`PascalVOC-SP` 上仍为 0 篇 | 用复杂图精度（CIFAR-10、GIN、PascalVOC-SP）+ 同机同结构 BPTT 实测 GPU 耗时与显存 + 多 $T$ 成本摊销曲线形成正面碾压 |
| **6** | **“用带符号三值脉冲 `{-1,0,+1}` 是不是作弊？”** | DCGS (ICML 2025 §3.1) 与 SpikeZIP-TF (ICML 2024 §3.1) 采用三值脉冲；LIF-Stream (2026.11) 主张纯 `{0,1}` | 按 [`docs/DISCUSSION.md`](../DISCUSSION.md) D12 方案 (c)：**纯单极性 `{0,1}` 与带符号三值 `{-1,0,+1}` 分栏对照报告**，并注明 Loihi 2 / SpiNNaker 2 对三值脉冲的硬件支持 |

---

## 五、高分“首页图（Figure 1）与首页表（Table 1）”设计范式库

结合团队作图规范（PowerPoint 绘制、顶会配色、图上几乎不放文字），提炼 5 种最适配论文一的视觉模板：
1. **范式 A（四维碾压首页表，源自 `AdaFire AAAI 2025` Table 1）**：`Method | Paradigm | T | Acc / F1 | Energy (SOP/mJ) | Prep GPU-Time`，30 秒直观展示“精度齐平 + 低步 + 节能 + 分钟级免训练”；
2. **范式 B（帕累托气泡散点图，源自 `SpikeZIP-TF ICML 2024` Fig. 1）**：横轴时间步/算术能耗，纵轴测试精度，点形区分 ANN / QNN / 直接训练 / 朴素转换 / 本文，气泡大小映射获取成本；
3. **范式 C（模态失败诊断引入图，源自 `Spiking-YOLO` & `Lan 3D ICCV 2023` Fig. 1）**：左图展示标准 2D 转换照搬到视觉 GNN 为何崩盘（有符号残差、入度分组误差、GIN 跨层相位失配），右图展示修正后的恢复曲线；
4. **范式 D（范式能力矩阵表，源自 `SNN Calibration ICML 2021` Table 1）**：4 类路线 × 6 项能力勾叉表；
5. **范式 E（多 $T$ 成本摊销折线图，源自 `Inference-Scale CVPR 2025` Fig. 1 & Table S5）**：横轴为所需部署的 $T$ 档位数（1→5 档），纵轴为累计 GPU 小时——展示转换法水平恒定 vs 直接训练阶梯攀升。

---

## 六、映射至论文一方案（[`docs/PROPOSAL.md`](../PROPOSAL.md) §6）的 6 条可落地建议

1. **升级价值框架为“两层账 + 五维闭环”**：在现有四维（精度、延迟、获得成本、能效）之上显式补入第 5 维——**“零架构改动即插即用 + 单次转换弹性多 $T$ 摊销”**，并用“第一层对 ANN（低功耗/硬件入口）+ 第二层对直接训练（免训练/高精度/低成本）”的清晰叙事贯通全文。
2. **引言采用“Spiking-YOLO + Lan 3D + AdaFire”融合三段式**：先立视觉 GNN 转换空白，再用源码级诊断图揭示图特有四堵墙（有符号残差、入度时序不均匀、GIN 多分支相位错位、MoNet 多核连续边权），最后以首页 Table 1 + Figure 1 收尾。
3. **成本比较强制“双口径 + 多 $T$ 摊销曲线”**：同时报（a）存量教师边际转换成本，与（b）含教师从零训练在内的多 $T$ 累计摊销曲线。
4. **能效比较采用“三参照 + 诚实拆项 + 同精度 `SOP90/95`”**：统一 Horowitz (2014) 45nm 常数（弃用跨代芯片虚高倍数），补齐同位宽 INT8 权重 SNN 对照与达到“教师 − 1 点”所需总 SOP，并主动讨论片上 SRAM 访存。
5. **用 `PascalVOC-SP` 拉开对直接训练的“复杂图可扩展性”落差**：8 层 496K 参数、平均 479 节点、21 类分割图能显著放大直接训练 BPTT 的显存/精度痛点，凸显免训练转换优势。
6. **方法节增设半页“神经形态硬件兼容映射说明”**（仿 DCGS ICML 2025 §4.3）：明确交代单极性/三值脉冲硬件支持及 GCN 有向 8-NN 度数折叠为纯 AC 的机制。

---

## 七、精选文献速查矩阵（24 篇，附核对深度与出处）

| # | 论文与作者 | 发表处与年份 | 出处链接 | 核对深度 | 核心价值叙事与最值得借鉴之处 |
| --- | --- | --- | --- | --- | --- |
| 1 | Diehl et al., *Fast-classifying, high-accuracy spiking deep networks...* | IJCNN 2015 | [DOI](https://doi.org/10.1109/ijcnn.2015.7280696) | 元数据 + 二手核对（Rueckauer 2017 / Li 2021 详引） | 权重归一化开创之作；提出首脉冲早出与精度保真 |
| 2 | Rueckauer et al., *Theory and Tools / Conversion of Continuous-Valued...* | NIPS-W 2016 / Frontiers 2017 | [arXiv:1612.04052](https://arxiv.org/abs/1612.04052) / [DOI](https://doi.org/10.3389/fnins.2017.00682) | **全文 PDF 精读**（arXiv 版） | 软重置理论、BN 融合、99.9% 分位数归一化；强调事件驱动与早出推理 |
| 3 | Sengupta et al., *Going Deeper in Spiking Neural Networks* | Frontiers Neurosci 2019 | [arXiv:1802.02627](https://arxiv.org/abs/1802.02627) | **全文 PDF 精读** | 首次把转换推至深层 VGG/ResNet 与 ImageNet，立住深度可扩展性 |
| 4 | Rathi et al., *Enabling Deep SNNs with Hybrid Conversion and STDB* | ICLR 2020 | [arXiv:2005.01807](https://arxiv.org/abs/2005.01807) | **全文 PDF 精读** | 展示纯转换 $T=2500$ 的能耗劣势与纯 BPTT 显存爆炸，以转换作初始化缩减 $10\text{--}25\times$ 步数 |
| 5 | Kim et al., *Spiking-YOLO* | AAAI 2020 | [arXiv:1903.06530](https://arxiv.org/abs/1903.06530) | **全文 PDF 精读** | **目标检测破冰首篇**；诊断回归高精度 + 通道欠激活 + LeakyReLU（注意 Table 2 跨硬件 280× 口径勿盲抄） |
| 6 | Deng & Gu, *Optimal Conversion of Conventional ANNs to SNNs* | ICLR 2021 | [arXiv:2103.00476](https://arxiv.org/abs/2103.00476) | **全文 PDF 精读** | 逐层转换误差分解与 $\theta/(2T)$ 偏置位移最优理论 |
| 7 | Li et al., *A Free Lunch From ANN: SNN Calibration* | ICML 2021 | [arXiv:2106.06984](https://arxiv.org/abs/2106.06984) | **全文 PDF 精读** | **首页 Table 1 典范**；首次提出“1000 样本、几分钟、免费午餐 + 动态 $T$ 弹性权衡” |
| 8 | Bu et al., *Optimal ANN-SNN Conversion (QCFS)* | ICLR 2022 | [arXiv:2303.04347](https://arxiv.org/abs/2303.04347) | **全文 PDF 精读** | 首次将转换压至超低延迟 $T=2\text{--}4$；App. A.8 Table S5 首倡同精度能耗比 |
| 9 | Li & Zeng, *Efficient and Accurate Conversion with Burst Spikes* | IJCAI 2022 | [arXiv:2204.13271](https://arxiv.org/abs/2204.13271) | **全文 PDF 精读** | 引入生物突发脉冲降低低步不均匀误差 |
| 10 | Zhu et al., *SpikingGCN* | IJCAI 2022 | [arXiv:2205.02767](https://arxiv.org/abs/2205.02767) | **全文 PDF 精读** | **反向靶子**：直接训练脉冲图代表，Appendix A 以算子兼容与精度劣势质疑自动转换 |
| 11 | Hu et al., *Fast-SNN: Converting Quantized ANN* | IEEE TPAMI 2023 | [arXiv:2305.19868](https://arxiv.org/abs/2305.19868) | **全文 PDF 精读** | 建立空间 $b$-bit 量化与时间 $T=2^b-1$ 步严格等价映射；拓展至分类/检测/分割（$T=3/7/15$） |
| 12 | Hao et al., *Reducing Conversion Error through Residual Membrane Potential (SRP)* | AAAI 2023 | [arXiv:2302.02091](https://arxiv.org/abs/2302.02091) | **全文 PDF 精读** | 专攻不均匀误差（unevenness error），揭示残差膜电位信息 |
| 13 | Lan et al., *Efficient Converted SNN for 3D and 2D Classification* | ICCV 2023 | [CVF PDF](https://openaccess.thecvf.com/content/ICCV2023/papers/Lan_Efficient_Converted_Spiking_Neural_Network_for_3D_and_2D_Classification_ICCV_2023_paper.pdf) | **全文 PDF 精读** | **3D 点云破冰首篇**；首页 Fig. 1 直观对比 2D vs 3D 转换失败诊断，极具写作参考价值 |
| 14 | Wu et al., *FTBC: Forward Temporal Bias Correction* | ECCV 2024 | [arXiv:2403.18388](https://arxiv.org/abs/2403.18388) | **全文 PDF 精读** | 批判 QCFS 改激活重训会损伤原 ANN 精度与泛化性，主打纯前向免反传时间偏置校准 |
| 15 | You et al., *SpikeZIP-TF: Conversion is All You Need for Transformer-based SNN* | ICML 2024 | [arXiv:2406.03470](https://arxiv.org/abs/2406.03470) | **全文 PDF 精读** | **反击直接训练旗帜**；Fig. 1 规模气泡图 + Table 7 训练时间/kWh 实测对比（省 160× 训练电耗） |
| 16 | Cao et al., *Spiking Diffusion Models* | IEEE TAI 2024 | [arXiv:2408.16467](https://arxiv.org/abs/2408.16467) | **全文 PDF 精读** | 将 SNN 与转换思路首次推入高算力扩散生成模型，主打 `~60%` 节能与多求解器通用性 |
| 17 | Hwang & Kung, *One-Spike SNN* | IEEE TETC 2025 | [arXiv:2403.08786](https://arxiv.org/abs/2403.08786) | **全文 PDF 精读** | **文本 GCN 转换首篇**；单脉冲相位编码，主打零架构约束、零重训与低发放率 |
| 18 | Wang et al., *Adaptive Calibration (AdaFire)* | AAAI 2025 Oral | [arXiv:2412.16219](https://arxiv.org/abs/2412.16219) | **全文 PDF 精读** | **首页 Table 1 巅峰范本**（`0.09h` vs `742.51h`）；首创输入感知自适应早退 IAT，覆盖 2D/3D/检测/分割 |
| 19 | Bu, Li, Yu, *Inference-Scale Complexity in ANN-SNN Conversion* | CVPR 2025 | [arXiv:2409.03368](https://arxiv.org/abs/2409.03368) | **全文 PDF 精读** | QCFS 作者亲转免训练；提出推理级复杂度、耗时与 $T$ 解耦（恒定 `92.73s`）、直接消费 TorchVision 权重 |
| 20 | Huang et al., *Differential Coding for Training-Free Conversion (DCGS)* | ICML 2025 | [arXiv:2503.00301](https://arxiv.org/abs/2503.00301) | **全文 PDF 精读** | 差分编码按需停止发脉冲；$T=4$ 免训练转 EVA02-L 达 `89.72%`；专设 §4.3 硬件电路实现节 |
| 21 | Chen et al., *FAS* & *LAS (OPT-66B)* | arXiv 2025 / AAAI 2026 | [FAS 2502.04405](https://arxiv.org/abs/2502.04405) / [LAS 2505.09659](https://arxiv.org/abs/2505.09659) | **全文 PDF 精读** | 大模型时代杀手锏：以 GPT-3 训练耗电与 66B 尺度证明只有转换能落地超大规模脉冲 LLM |
| 22 | Wang et al., *MBE Transformer*；Liu et al., *TPC*；Gu et al., *PRIME*；Oh & Lee, *LIF-Stream* | AAAI 2026 / arXiv 2026.11 | [2508.07710](https://arxiv.org/abs/2508.07710) / [2611.39006](https://arxiv.org/abs/2611.39006) / [2611.30277](https://arxiv.org/abs/2611.30277) / [2611.27322](https://arxiv.org/abs/2611.27322) | **全文 PDF 精读** | 2026 最前沿风向：全面真免训练、预测编码降脉冲、硬件比特/移位原语对齐、流式跨帧复用 |
| 23 | Davidson & Furber, *Comparison of ANNs and SNNs on Digital Hardware* | Frontiers Neurosci 2021 | [DOI](https://doi.org/10.3389/fnins.2021.651141) | **全文 PDF 精读** | **硬件批判必读**：揭示同工艺数字硬件下多步率编码因反复读权重与膜电位而输给 ANN |
| 24 | Lemaire et al., *Analytical Estimation of SNN Energy Efficiency*；Dampfhoffer et al., *Are SNNs Really More Energy-Efficient?* | LNCS 2023 / IEEE TETCI 2022 | [arXiv:2210.13107](https://arxiv.org/abs/2210.13107) / [DOI](https://doi.org/10.1109/tetci.2022.3214509) | Lemaire **全文精读**；Dampfhoffer **仅元数据与检索摘录** | 量化证明片上访存主导总能耗（Lemaire Table II 占 99.8%），只有极高脉冲稀疏度与低 $T$ 才真省电 |
