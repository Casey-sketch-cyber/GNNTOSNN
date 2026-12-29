# 05c · 两库完整排程和复算器的演练记录

所有数值检查在原实验室服务器执行。此处只有人造数据和工具回执，没有真实标签、准确率或训练轨迹。正式排名须另行审批。

按[集成方案](05c-integration.md)，`826f627c798842470d018b74d76dd7f1b94eb373` 执行 [author_exercise](../scripts/author_exercise.py)。单线程、串行、显卡不可见。起止为 2026-12-27T11:44:32.643581+00:00 至 2026-12-27T12:19:06.165123+00:00。共 160 个拟合单元、40 个无标签预测单元和 20 个计分单元。H、Y 合计 40 份已重封。临时目录名为 `exercise-zkpek3if`。程序核对了同一试验的承接关系。另核对临时目录唯一、分折摘要与各阶段版本、时间窗口、上一阶段报告摘要相符。

| 检查项 | SHA256 |
|---|---|
| [演练总表](../results/gin-author/exercise.json) | 905f75262977404472b7af7f89c822c7ec9deb0675469102f8838afcccc246b5 |
| `synthetic.json` | 4ff47db056be407cdea8e61f2c658078540e0825803521d038b6cf4fe1314368 |
| 演练拟合总表 | c99c426e0ecfc6a9a9da84a92e68e30e849061821c8b8447062bf71df1abcc48 |
| 演练预测总表 | acfb8f31983d5f3f58bde196693267b7c32ea600d885359f15bfc3f3e453f989 |
| 演练计分总表 | 114e66a836a23ca47faca0bd1829e836b7e2e0d6fc6332f2599e25c91f3e88f9 |
| [独立核查程序](../scripts/author_verify_b.py) | faa242fabeee82e27787b15bd57d96467cd27d6046013d7ff373883aa06112a1 |
| 独立二分类演练轨迹 | 4d9a743b1324b774cb48eaec8dda8968ff7feaf769e603e8ccdf237a27499681 |
| 独立五分类演练轨迹 | 7691053b1caace9fd021c96766ca76b2614233bd815a0cab110735b0f2b13746 |
| 独立拟合核查回执 | 4af38474faace20b554ef6f7b3678014cbdbe6c04d6578a5c17633e96c497a74 |
| 独立计分核查回执 | adcd0e46610fc15fda8d81d088a32de4910bd3fb2180d7ee9e8b4b24d2d7c814 |

随后在提交 c0b5203e2844059b44bda603bb0f2a895e27a9c6 上按[复算协议](05c-recheck.md)读取同一批人造记录。进程正常退出，日志最后输出 `negative-test-passed`。负例通过表示复算器拒绝了调换排序的结果。另有[长轨迹与错误样例](../results/gin-author/audit-test.json)和[小规模越界拦截](../results/gin-author/chain-test.json)。本次演练缩短了神经训练，使用 CPU。实图拟合之前还须完成 GPU 和启动环境检查。
