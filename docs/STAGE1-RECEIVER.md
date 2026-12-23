# 03e 执行与复核

按[登记稿 3bec38e](../tasks/03e-codex-receiver-timing.md)和 [PR #17 书面审查](https://github.com/Casey-sketch-cyber/GNNTOSNN/pull/17)执行。只处理两套标准 GIN 的训练图，不进入验证和测试。原 [G1、C2、P1](../results/stage1/summary.md)仍未通过。若发现流程中断、任一关键来源不符或出现无法解释的参照差异，保留现场，记未定并交三方讨论。

## 复核顺序

1. 合成图检查用 `python -m pytest -q tests/test_receiver_timing.py tests/test_receiver_gate.py tests/test_receiver_io.py`。运行环境见[阶段 0](STAGE0.md)。只读旧图摘要与历史成绩，不需要真实数据或权重。三组手算例见[任务第 2 节](../tasks/03e-codex-receiver-timing.md)。
2. [一次性队列](../scripts/receiver_queue.py)只接受干净执行副本的完整提交号。外层记录时段和退出状态，每一阶段及每位教师都有排他开始标记。CPU 核验为 `check-gin`。[工作进程](../scripts/receiver_timing.py)只构造无标签图，[主程序](../src/gnn2snn/convert/receiver_timing.py)按步遍历模型，[另一份实现](../scripts/receiver_reference.py)从参数直接构造图运算并按层递推。CPU 只比较表、发放次数、读出和平移、E，不计算正确数，没有候选排名。
3. [锁表核验](../scripts/receiver_io.py)核对历史公开 JSON 以及服务器上保存的完整 03b 文件和张量。实际仅取八处 ReLU 的逐通道阈值。校准完的八倍 λ 整数表和读出另存。同轮 A 与历史 A 保留不同字段。额外读数 `legacy_offset` 用同一份当轮 A 原始输出代回旧平移，便于单独看平移的影响，不能作为候选。
4. [逐层读数](../src/gnn2snn/convert/receiver_metrics.py)在推理后分析已捕获的四步电流，逐位置检查 A 与原 IF 的发放和电位。每层保存实际次数、按出度加权次数、前缀与末次数误差的整数分子、相对激活误差和偏差、容差边界及理论运算数。前缀分子为 16 倍的平方误差和。术语 `over` 和 `under` 直接按次数相对 q 定义。误差能量分母为该层所有教师激活的平方和。
5. [审计程序](../scripts/audit_receiver.py)检验来源、批次与完整性，[整数门槛](../src/gnn2snn/receiver_gate.py)按登记稿执行。重采样以图为单位，公开原序的三列判定差合计，列序 J−A、J−M、J−R。各次私有配对差、锁表、权重和数据不入库。各臂计时含模拟器开销，不能直接推断硬件延时。

## 服务器命令

仅说明执行顺序，已占用的队列禁止重新运行。按 [STAGE0](STAGE0.md) 检查账户、挂载、额度和空闲卡。下列变量依次指向训练图、教师、阶段 1 目录、03b 私有表的根目录、独占新目录和执行提交号。工作目录为干净仓库根，设置 `PYTHONPATH="$PWD/src"`。先做 CPU 核验并审阅其输出。

```bash
mkdir "$OUT"
args=("$DATA" "$TEACHERS" "$STAGE" "$NODE" "$OUT" "$COMMIT")
CUDA_VISIBLE_DEVICES="" python scripts/receiver_queue.py check-gin "${args[@]}"
python scripts/report_receiver.py check-gin "$OUT" "$COMMIT"
```

两项核验通过后才可在一张空闲卡上执行种子 100。实验室命令用 `GPU` 指定已复核的设备。外层超时覆盖整个正式队列，内层再预留十秒退出时间。队列只计算一次，离线生成摘要与复算不占卡。

```bash
timeout -k 3s 10795s lab-run "$GPU" python scripts/receiver_queue.py 100 "${args[@]}"
CUDA_VISIBLE_DEVICES="" python scripts/report_receiver.py 100 "$OUT" "$COMMIT" --build
```

[汇总程序](../scripts/report_receiver.py)默认只做离线复算。`--build` 只在服务器使用一次。确认批必须先核查全部条件、数值差异和剩余额度，随后从已公开的提交取 `published-100.json`，用 `--published` 传入独立文件。101 队列与摘要命令另传该参数，超时时长也须扣除首批实际用时。未触发时不创建确认批，不自动继续。只在 100 过线也只能报告探索结果。

## 只读复算

在保存了公开记录的仓库根目录执行。把 `ROOT` 指向本轮公开结果目录，`COMMIT` 取自运行凭证的 `commit` 字段。缺文件时不生成替代值。

```bash
python scripts/report_receiver.py check-gin "$ROOT" "$COMMIT"
python scripts/report_receiver.py 100 "$ROOT" "$COMMIT"
```

只有完成确认后才追加对应的 101 复算。公开核查能复算分母、计数、门槛、时段与区间。要从图电流复现参数与按图预测仍需服务器私有文件，不能由公开摘要反推。

## 本次执行记录

执行版本 `94511ec74158475c2fb87e7ee05999d31d811392`。首批运行结束。只读 [100 的判定](../results/stage1/receiver-timing/gate-100.json)、[文件与表摘要](../results/stage1/receiver-timing/published-100.json)和[按图配对的差值](../results/stage1/receiver-timing/paired-100.json)，三种 A 参照下均不触发 101。第二批未运行，保留空值。待核对旧 A 的数值差异。未动旧结果。

- 本地回归 200 项通过、4 项按环境跳过。服务器对同一执行版本运行仓库全套回归，204 项通过。里面的 [U1 旧检查](../tests/test_graphs.py)另对各划分运行[数据结构统计](../src/gnn2snn/graphs/stats.py)，批次排除标签和边属性，无模型预测或分类结果。03e 实验程序仅按训练划分装入数据。随后常规回归不再启用 U1。
- [CPU 核验](../results/stage1/receiver-timing/queue-check-gin.json)分别检查[手写数字](../results/stage1/receiver-timing/check-0.json)和[彩色图](../results/stage1/receiver-timing/check-1.json)，程序独立计算的选档、逐位置次数、读出、平移和 E 均相同。CPU 4 线程，耗时约 161.74 秒。
- 三方均在运行前同意登记稿，Claude 书面审签。另请两位复看代码。Claude 的实现复核意见在正式 GPU 运行前收到，Gemini 的实现复核意见在运行后收到，均同意。已核对 8 份教师及 24 份旧表文件，初态、恒流和配对判据按原文执行。
- [GPU 队列](../results/stage1/receiver-timing/queue-100.json)在单张 RTX 6000D 顺序执行，1 个 CPU 线程，仅一次尝试，含初始化和教师切换共约 24.10 秒。系统未报告时钟已同步，两种计时之差小于 0.001 秒。取相对时长，不依赖服务器绝对时间。复算与核对清单在 CPU 上执行。
