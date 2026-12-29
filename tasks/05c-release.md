# 05c · 外测已计分，申请生成可复核的结果表

[计分许可](05c-score-approved.json)对应提交 `63e6d3d4b4721b1332d4a82fa63aabd4500ad8a2`。在原服务器 CPU 上从 2026-12-29T15:20:53.363090+00:00 到 2026-12-29T15:21:15.478360+00:00 完成唯一一次配对。父进程正常退出，核对 20 份认领、20 份只读计分回执。20 份 Y 重封，20 份 H 的元数据与预测结束时完全相同。未重训或重新预测。

[独立程序](../scripts/author_verify_b.py)的 score 模式在同一检出正常退出。使用[匿名计数](../results/gin-author/scored.json)，未再次读取图、标签、权重或预测包。每库核对 280 行计分、33 组配对序列和名次，浮点容差为 2×10⁻⁸ 个百分点。两步成功后才查看名次和成绩。按[事先规定的判据](05c-gin-author.md)，[复算回执](../results/gin-author/check-scored.json)显示 GAT 在两库均值最高，调优 GIN 二分类第 8，五分类第 5，均未胜出。没有参赛者触发事先登记的训练限制。按约定不启动机制研究或脉冲训练。

## 本次带回的匿名文件

原服务器核对文件类型、来源、摘要和敏感字段，传输到独立工作树后再次核对摘要。只保留以下九份。恢复和资源收据本地用短文件名，原名见[训练恢复](05c-resume-started.md)所涉版本及[预测登记](05c-score-ready.md)，内容不改。原始包和权重留在服务器。

| 汇总或收据 | SHA256 |
|---|---|
| [fitted.json](../results/gin-author/fitted.json) | 9f72f26494338128930c1807748b3e5f52ae9b88dd985b98ceee2a28230018e6 |
| [predicted.json](../results/gin-author/predicted.json) | a579b48f1329ea0471fed6913c58cb3b380157fce6210e3236b9bfd5189aa417 |
| [scored.json](../results/gin-author/scored.json) | 8f4a3a4a9e3f8cea8b780fdb66bd6a76b9a759d2c65db56290aa862260e494aa |
| [check-scored.json](../results/gin-author/check-scored.json) | 30558855f78b203ee6e10420015c0c1dfd097a9ad54d221b9293dd6e835871d2 |
| [trials-rb.json](../results/gin-author/trials-rb.json) | d2a584300fd054f6c43fb45db559b61d30ea6c2b4fefa776cae3046f32218d3b |
| [trials-r5.json](../results/gin-author/trials-r5.json) | 9325c7a153faa52f807e4924eac1973bbdca16356fa51f274fde6750f61df28a |
| [check-fitted.json](../results/gin-author/check-fitted.json) | a2efc9ebe1d7c8a169bcc3834911c474ca4a2e98d275159910a862c63fac68ea |
| [resume.json](../results/gin-author/resume.json) | a45caec70290114389769b7d5a6dfbeb47681c590e6671b3b508bfc5c825a04c |
| [graphics.json](../results/gin-author/graphics.json) | 9c3313cb1f00d98a77898961cd9c558e31e6eea1e3e01cb4207e43c0d692a5e1 |

## 交付范围

待三方核对本提交后，在原服务器干净检出、隐藏 GPU、单线程 CPU 运行 [author_report](../scripts/author_report.py)。只读已归档的 A、B 匿名材料，重核 A 的计数、B 的训练轨迹和 B 的配对统计，再用[图表模板](../scripts/author_chart.html)生成可交互排名和完整结果表。两项输出按摘要核对，只提交 Markdown 表和结果说明。图表在对话展示。若发现不一致，保留文件送审，不得重新计分。版本链、引用与表格在交付前另行核对。
