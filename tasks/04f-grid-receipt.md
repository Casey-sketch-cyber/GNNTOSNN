# 04f · 0 卡提前完成四次训练的原件核对

2026-12-25 13:42 UTC。依据[负载调整记录](../docs/PROGRESS.md)和[归档规则](04f-quarantine.md)。此时 1 卡原队列日志尚未出现任何 `plus-grid`。0 卡四个进程和整个队列的退出码均为 0，各项各一次通过标记，均无额外复测。不打开分数，只计算原始文件的 SHA-256。

| 原件 | SHA-256 |
| --- | --- |
| `training/plus-grid-s802-T0.json` | `448a3453dbdc0e16d85d78f824d58928640d8649749236de8a72b029e2852f32` |
| `probes/plus-grid-s802-T0.json` | `a7238fa8fbf94ae531e37ffdfdc078c51ebbbc29bd619bc5c6bd6e19abca75e3` |
| `training/plus-grid-s803-T0.json` | `58d37a82a5d319d5a431089e084e75ac2192db79d9058a8aa202dec80689b0b0` |
| `probes/plus-grid-s803-T0.json` | `d7948c0f33d3927edbf795566313ee95971ff5c453d5d7dc22564b938e3bf87a` |
| `training/plus-grid-s804-T0.json` | `8d3d2ad2dbb0f079513e1baa1e9e1b09726eb778ad19f5b3fdc4cdd290746d77` |
| `probes/plus-grid-s804-T0.json` | `29ca6562dbc3d43a39711746a9a0aa8cbed2d7b9480ebb1ffbb76ffd3e6b7c80` |
| `training/plus-grid-s805-T0.json` | `28bf2883aa92218e9842ddfcf84acb016400f3be9485b4ba8ebf2febaa1e034d` |
| `probes/plus-grid-s805-T0.json` | `f9b0a97f251cd0ae61e1d820e3afdd918dc01cf9780199082963a1d2254092e6` |

等原队列结束后，同时检查每项训练和体检文件的字节指纹未变、没有新增复测、原队列各自先打印跳过再打印核验通过。已完成项的训练权重与断点还须和原登记交叉核对。
