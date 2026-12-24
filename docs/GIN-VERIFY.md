# CIFAR10-SP 普通与脉冲 GIN 补充比较的复核

复核范围包括[历史配方补项](../tasks/04d-codex-gin-extension.md)、[并发预检](../tasks/04e-codex-gin-concurrency.md)、[优化前后协议](../tasks/04e-codex-gin-fair.md)。负责人在本次验证中授权 Codex 与 Claude Opus 5.6 合作，不等待 Gemini 恢复额度。两方均已在运行前确认补项、开发输入和公平训练的范围与实施。没有推进阶段 2、调低 G1 或替换原教师。

## 固定版本

| 用途 | 版本 | 可追溯记录 |
| --- | --- | --- |
| 历史教师和原四步、标准八步 | 原教师 0c695b5、D15 14e6e3f、直接训练 42eaf7f | [原表](../results/direct/summary.md) |
| GIN+ 八步补项 | 4e25d3b961d99dd15553343058bd2979c4f02965 | [入口](../scripts/gin_extension.py) |
| 合成并发预检 | eabbcc4d272276a804090357b758f1bb2ecd1c83 | [32 项原始计时](../results/gin-verify/concurrency.jsonl) |
| 逐批输入核对 | d6c5e524868b837f315ba0bb559b22c8f43c1391 | [候选矩阵与核对凭据](../results/gin-verify/inputs.json) |
| 独立公平比较的训练 | 0c1dba6f5d34e3c583bd4c825ce4a3b505fcd01b | [训练入口](../scripts/gin_fair.py)、[优化器与断点](../scripts/gin_learn.py) |

公开记录只含设置、数值和校验信息。图、参数、断点、原始运行日志保留在服务器个人目录。下文命令只用于解释各次运行。现有登记和测试凭据永久保留，复核时不重新训练、切换输出位置或加载测试集。

## 准确率问题

同一骨架内的参数张量形状和总数一致，普通版用 ReLU，脉冲版采用 IF、多步联合归一化、跨步共享的 dropout 掩码与时间平均。标准档用分层求和读出，强档采用 D15、前馈层和均值读出，二者各与同骨架的版本对照。不能用强版脉冲对标准普通版的绝对差值代表激活机制的收益。

把[原有结果](../results/direct/summary.md)与新的公平对照分开。前者的标准普通版以末轮评测，脉冲版另行调过学习率与阈值。新的原配方对照保留历史起点，用相同训练编号和选轮规则重新获得成绩。优化后比较使用事先列出的等量候选，另有扩大普通版搜索和按训练时间估算的敏感性检查。只复用现有公式定义，权重从头训练。预先看过同一测试划分上的历史结果，不能把新编号称作新的测试集。

## 操作记录

1. 按 [阶段 0](STAGE0.md) 锁定环境检查身份、个人目录、数据、配额和 GPU。每个版本使用单独的已核对工作树。运行期间该副本不切换提交或抓取新的分支引用。进程内 OMP、MKL、torch 各一线程。每个进程用 lab-run 显式选择一张卡，CPU 按同侧物理核分配。脚本从仓库根目录运行，PYTHONPATH 指向 src。
2. [04d](../scripts/gin_extension.py) 使用 register 登记，train 0、train 1 同卡独立训练各 200 轮。训练输出重定向，结果封存前只查看轮数、耗时、硬件和错误。verify 锁住运行目录，核对双方复核过的训练提交、教师记录、末轮断点、选中权重与永久凭据。只导出两份正式 JSON。
3. [并发预检](../scripts/gin_concurrency.py) 在另一张卡运行。按 95% 峰值规则选整批读取时，普通标准版 4 个进程，八步脉冲标准版 1 个，强档两方均为 8 个。实际并发还受待训练任务数、显存和可用卡限制。合成图计时只作排程。训练和验证均用 [预检](../scripts/gin_preflight.py) 比对过的加载器。普通版与脉冲版共用实现，逐批检查未接触测试图。
4. [04e](../scripts/gin_fair.py) 使用 register 登记。timing 依次测 gin-a、gin-s、plus-a、plus-s，分别代表普通标准、脉冲标准、普通强版、脉冲强版。在独占一张卡时各测四个训练轮次，去掉首轮；另一卡同时有 04d 训练，主机资源共享。标定结果用于估计成本，不能代表独占整台机器的吞吐。
5. train 的阶段名 screen、final、base、best、extra、sweep 依次对应初筛、决选、原配方确认、优化确认、扩大搜索确认及步数迁移。base-final 只合并两个相互独立的队列。每批任务用互不重叠的 lane 和 width 分配。确定性规则从开发日志计算清单，出现同配方同种子时只读并校验已完成训练。确认训练不参与选参，不自动触及测试集。
6. [独立评测](../scripts/gin_assess.py) 的 freeze 复核完整训练清单、GPU 标定、每个训练编号的参数初值、采样器、轨迹、选中断点和权重，封存唯一清单。evaluate 在单卡上对每份新确认权重一次性计算逐图对错。先落盘凭据，出现任何未完成痕迹均停止，禁止重复测。verify 复核清单中的每次评测。正确位按测试顺序从高位到低位打包，只公开逐图对错，不公开标签或类别预测。测试图片按同一下标重采样，训练编号两边独立重采样。
7. [统计程序](../scripts/gin_estimates.py) 和[汇总程序](../scripts/report_gin_verify.py) 用公开 JSON 复算。卡时按每张卡的窗口并集核算，时间戳为纳秒。进程小时不等于物理卡时。探索性多步迁移、扩大普通版预算和敏感性检查均不改主判定。

## 离线复算

使用本项目 CPU 锁定环境，设置 PYTHONPATH 指向仓库内的 src，执行以下只读检查。汇总检查不需要原图和权重。

```bash
python -B scripts/report_gin_verify.py --check
python -B -m pytest -q tests/test_gin_extension.py tests/test_gin_fair.py tests/test_gin_assess.py tests/test_gin_estimates.py tests/test_gin_report.py
```
