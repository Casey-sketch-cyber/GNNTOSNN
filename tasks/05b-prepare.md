# 05b 数据阶段的放行范围

三方 R1、R2 独立意见与交叉回应后，Codex、Claude Opus 5.6、Gemini 4 Neon 在 R3 明确同意 [886cdac 的研究协议](05b-reddit-gin.md)。仅放行官方原件转存、实现开发和服务器合成测试。未解包真实图、未训练或查看本轮成绩。实验室服务器检查无告警。主控不能核实或修改自身思考档。另两方回执分别是 ultrathink（ultracode 开启）和 xhigh。

## 原件与环境

[官方下载表](https://chrsmrrs.github.io/datasets/docs/datasets/)与[格式](https://chrsmrrs.github.io/datasets/docs/format/)均已打开核对。2026-12-27 服务器直连 HTTPS 时证书域名不匹配，未绕过证书校验。本机只把正常校验的 HTTPS 字节流经 SSH 送入原服务器个人目录，不落地解包、不执行数值任务。SHA256 是本次接收记录，不宣称发布者签名。

| 下载 | 服务器收到 UTC | 字节数 | SHA256 |
|---|---|---:|---|
| [REDDIT-BINARY](https://www.chrsmrrs.com/graphkerneldatasets/REDDIT-BINARY.zip) | 05:17:06 | 10727814 | 982dc64ddade42a6365ba9c93f5080d0b9d315df0df492b57fd9fbb7e40dbe16 |
| [REDDIT-MULTI-5K](https://www.chrsmrrs.com/graphkerneldatasets/REDDIT-MULTI-5K.zip) | 05:17:39 | 32766071 | 68587783c33d54dd6107a1fc101594fd2b9d1af4e99cafe733636f383ae0c8ee |
| [NCI1](https://www.chrsmrrs.com/graphkerneldatasets/NCI1.zip) | 05:16:54 | 803036 | 10e1458f3bd9224f14e6d7627e74dcfd13e48d376d73935e7bd2900590ef1d82 |

Python 3.12.16，NumPy 2.5.5，SciPy 1.18.1，g++ 13.3.0。另四个隔离安装的 Linux wheel 在服务器按 PyPI JSON 中 SHA256 逐件验证，见[锁定文件](../requirements/countgin.lock)。不改共用 Python 环境。按仓库根目录设置 PYTHONPATH，依次包含 scripts、src 与本任务依赖。原件和输出传入两个不同的个人目录。服务器侧执行 `python -B -m countgin.prepare "$RAW" "$OUT"`，输出目录必须不存在，不运行官方原始程序。

## 数据与分组检查

- [数据入口](../scripts/countgin/prepare.py)要求只在获准版本直接追加一份 `tasks/05b-prepare-approved.json`，核对仓库、依赖版本及全部原件后开读。[加载](../scripts/countgin/graphs.py)不释放归档路径，只取所需整数列。检查连续的图指示和类数。非自环须方向配对且重数相同。单列自环、重复无向边的数量，再构造无自环无平行边的简单图。保留指示表全部节点。无向化、颜色细化、换边和特征均不读目标。NCI1 的类别码直接使用 0–63 的预留位置，不依赖全库类别频率。
- [C++ 实现](../scripts/countgin/graphs.cpp)每轮用完整整数向量作键（相同哈希仍逐元素比较）。颜色等价类只作相等判断，不作大小特征。0–5 轮直方图用每轮排好序的定宽整数序列拼接判等。各轮颜色字典是无监督的精确符号重命名，无频率阈值、拟合或统计量。核特征最终按 T 词表匹配，不能按颜色编号大小学习。图号只定位输入与固定换边流。双边抽样同一图内不放回抽两条，端点须四异，两种交叉配对等概率。少于两条边无可用边对，记零次尝试。
- 对每图核对换边前后端点、度与逐点类别和 DeepSets 原材料。记录连通分量、换边接受次数与最终消失的原边数。核对分组不跨折、无遗漏、同一组内冲突保留。T 和 V 各含输入和对应目标。H 仅有无标签图，Y 只有标签和组别，各自单独封存为权限 000。文件按外折独立存放，权限防误用，同一图在其他折仍按其他折角色出现。准备后禁止脚本外查阅样本和标签。
- [10 项合成测试](../tests/test_countgin_prepare.py)在原服务器、提交 a2c5b20 通过，另有环境依赖的两个 TorchScript 弃用提示。覆盖边、重命名、空图边集、不可换边的星形、可换图、逐点输入、同签名非同构、冲突组与分折、封存及拒绝覆盖。真实统计只取数量、分布、重复冲突、换边与校验摘要，不返回原图或标签序列。
- R4 只申请三方明确同意这一步。任何校验失败立即保留现场、停止该阶段并共同复核。数据步骤不得训练。拟合、无标签推理、计分分别另审。
