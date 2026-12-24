# 04e 训练与测试明细

主选择、原配方和探索共用相同权重时只计一次。a 为普通版，s 为脉冲版，plus 为 D15 强档。开发种子 701、702 不做测试。参数依次为学习率倍数、权重衰减、dropout、IF 阈值。训练链接中有全部逐轮记录，测试链接含逐图对错和封存摘要。

| 分组 | 用途 | 训练记录 |
| --- | --- | --- |
| gin-a | 原配方 | [gin-a-00-s801-T0](fair/training/gin-a-00-s801-T0.json)、[gin-a-00-s802-T0](fair/training/gin-a-00-s802-T0.json)、[gin-a-00-s803-T0](fair/training/gin-a-00-s803-T0.json)、[gin-a-00-s804-T0](fair/training/gin-a-00-s804-T0.json)、[gin-a-00-s805-T0](fair/training/gin-a-00-s805-T0.json)、[gin-a-00-s806-T0](fair/training/gin-a-00-s806-T0.json) |
| gin-a | 选中配方 | [gin-a-06-s801-T0](fair/training/gin-a-06-s801-T0.json)、[gin-a-06-s802-T0](fair/training/gin-a-06-s802-T0.json)、[gin-a-06-s803-T0](fair/training/gin-a-06-s803-T0.json)、[gin-a-06-s804-T0](fair/training/gin-a-06-s804-T0.json)、[gin-a-06-s805-T0](fair/training/gin-a-06-s805-T0.json)、[gin-a-06-s806-T0](fair/training/gin-a-06-s806-T0.json) |
| gin-a | 扩大搜索 | [gin-a-23-s801-T0](fair/training/gin-a-23-s801-T0.json)、[gin-a-23-s802-T0](fair/training/gin-a-23-s802-T0.json)、[gin-a-23-s803-T0](fair/training/gin-a-23-s803-T0.json)、[gin-a-23-s804-T0](fair/training/gin-a-23-s804-T0.json)、[gin-a-23-s805-T0](fair/training/gin-a-23-s805-T0.json)、[gin-a-23-s806-T0](fair/training/gin-a-23-s806-T0.json) |
| gin-s | 原配方 | [gin-s-05-s801-T8](fair/training/gin-s-05-s801-T8.json)、[gin-s-05-s802-T8](fair/training/gin-s-05-s802-T8.json)、[gin-s-05-s803-T8](fair/training/gin-s-05-s803-T8.json)、[gin-s-05-s804-T8](fair/training/gin-s-05-s804-T8.json)、[gin-s-05-s805-T8](fair/training/gin-s-05-s805-T8.json)、[gin-s-05-s806-T8](fair/training/gin-s-05-s806-T8.json) |
| gin-s | 选中配方 | [gin-s-05-s801-T8](fair/training/gin-s-05-s801-T8.json)、[gin-s-05-s802-T8](fair/training/gin-s-05-s802-T8.json)、[gin-s-05-s803-T8](fair/training/gin-s-05-s803-T8.json)、[gin-s-05-s804-T8](fair/training/gin-s-05-s804-T8.json)、[gin-s-05-s805-T8](fair/training/gin-s-05-s805-T8.json)、[gin-s-05-s806-T8](fair/training/gin-s-05-s806-T8.json) |
| gin-s | 四步迁移 | [gin-s-05-s801-T4](fair/training/gin-s-05-s801-T4.json)、[gin-s-05-s802-T4](fair/training/gin-s-05-s802-T4.json) |
| gin-s | 十六步迁移 | [gin-s-05-s801-T16](fair/training/gin-s-05-s801-T16.json)、[gin-s-05-s802-T16](fair/training/gin-s-05-s802-T16.json) |
| plus-a | 原配方 | [plus-a-00-s801-T0](fair/training/plus-a-00-s801-T0.json)、[plus-a-00-s802-T0](fair/training/plus-a-00-s802-T0.json)、[plus-a-00-s803-T0](fair/training/plus-a-00-s803-T0.json)、[plus-a-00-s804-T0](fair/training/plus-a-00-s804-T0.json)、[plus-a-00-s805-T0](fair/training/plus-a-00-s805-T0.json) |
| plus-a | 选中配方 | [plus-a-00-s801-T0](fair/training/plus-a-00-s801-T0.json)、[plus-a-00-s802-T0](fair/training/plus-a-00-s802-T0.json)、[plus-a-00-s803-T0](fair/training/plus-a-00-s803-T0.json)、[plus-a-00-s804-T0](fair/training/plus-a-00-s804-T0.json)、[plus-a-00-s805-T0](fair/training/plus-a-00-s805-T0.json) |
| plus-s | 原配方 | [plus-s-00-s801-T8](fair/training/plus-s-00-s801-T8.json)、[plus-s-00-s802-T8](fair/training/plus-s-00-s802-T8.json)、[plus-s-00-s803-T8](fair/training/plus-s-00-s803-T8.json)、[plus-s-00-s804-T8](fair/training/plus-s-00-s804-T8.json)、[plus-s-00-s805-T8](fair/training/plus-s-00-s805-T8.json) |
| plus-s | 选中配方 | [plus-s-07-s801-T8](fair/training/plus-s-07-s801-T8.json)、[plus-s-07-s802-T8](fair/training/plus-s-07-s802-T8.json)、[plus-s-07-s803-T8](fair/training/plus-s-07-s803-T8.json)、[plus-s-07-s804-T8](fair/training/plus-s-07-s804-T8.json)、[plus-s-07-s805-T8](fair/training/plus-s-07-s805-T8.json) |
| plus-s | 四步迁移 | [plus-s-07-s801-T4](fair/training/plus-s-07-s801-T4.json)、[plus-s-07-s802-T4](fair/training/plus-s-07-s802-T4.json) |
| plus-s | 十六步迁移 | [plus-s-07-s801-T16](fair/training/plus-s-07-s801-T16.json)、[plus-s-07-s802-T16](fair/training/plus-s-07-s802-T16.json) |

| 记录 | 参数 | 轮数 | 选中轮 | 验证 | 测试 | 进程小时 | 峰值 MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [gin-a-00-s701-T0](fair/training/gin-a-00-s701-T0.json) | 1 / 0 / 0 / — | 170 | 106 | 58.46 | 未测试 | 0.1904 | 419.6 |
| [gin-a-00-s801-T0](fair/training/gin-a-00-s801-T0.json) | 1 / 0 / 0 / — | 171 | 106 | 58.72 | [57.54](fair/evaluation/gin-a-00-s801-T0/report.json) | 0.1873 | 419.5 |
| [gin-a-00-s802-T0](fair/training/gin-a-00-s802-T0.json) | 1 / 0 / 0 / — | 167 | 109 | 57.94 | [56.76](fair/evaluation/gin-a-00-s802-T0/report.json) | 0.1841 | 419.5 |
| [gin-a-00-s803-T0](fair/training/gin-a-00-s803-T0.json) | 1 / 0 / 0 / — | 162 | 108 | 58.22 | [57.05](fair/evaluation/gin-a-00-s803-T0/report.json) | 0.1794 | 419.5 |
| [gin-a-00-s804-T0](fair/training/gin-a-00-s804-T0.json) | 1 / 0 / 0 / — | 145 | 127 | 52.76 | [51.83](fair/evaluation/gin-a-00-s804-T0/report.json) | 0.1635 | 419.5 |
| [gin-a-00-s805-T0](fair/training/gin-a-00-s805-T0.json) | 1 / 0 / 0 / — | 136 | 125 | 54.50 | [53.42](fair/evaluation/gin-a-00-s805-T0/report.json) | 0.1567 | 419.6 |
| [gin-a-00-s806-T0](fair/training/gin-a-00-s806-T0.json) | 1 / 0 / 0 / — | 163 | 97 | 58.66 | [57.26](fair/evaluation/gin-a-00-s806-T0/report.json) | 0.1948 | 419.6 |
| [gin-a-01-s701-T0](fair/training/gin-a-01-s701-T0.json) | 0.5 / 0 / 0 / — | 145 | 136 | 49.86 | 未测试 | 0.1625 | 419.6 |
| [gin-a-02-s701-T0](fair/training/gin-a-02-s701-T0.json) | 2 / 0 / 0 / — | 149 | 86 | 58.90 | 未测试 | 0.1671 | 419.6 |
| [gin-a-03-s701-T0](fair/training/gin-a-03-s701-T0.json) | 4 / 0 / 0 / — | 138 | 61 | 58.72 | 未测试 | 0.1547 | 419.6 |
| [gin-a-04-s701-T0](fair/training/gin-a-04-s701-T0.json) | 1 / 0.0001 / 0 / — | 165 | 112 | 59.64 | 未测试 | 0.1841 | 419.6 |
| [gin-a-04-s702-T0](fair/training/gin-a-04-s702-T0.json) | 1 / 0.0001 / 0 / — | 164 | 99 | 58.38 | 未测试 | 0.1882 | 419.5 |
| [gin-a-05-s701-T0](fair/training/gin-a-05-s701-T0.json) | 0.5 / 0.0001 / 0 / — | 146 | 116 | 50.60 | 未测试 | 0.1631 | 419.6 |
| [gin-a-06-s701-T0](fair/training/gin-a-06-s701-T0.json) | 2 / 0.0001 / 0 / — | 141 | 77 | 59.76 | 未测试 | 0.1576 | 419.6 |
| [gin-a-06-s702-T0](fair/training/gin-a-06-s702-T0.json) | 2 / 0.0001 / 0 / — | 148 | 89 | 59.30 | 未测试 | 0.1701 | 419.5 |
| [gin-a-06-s801-T0](fair/training/gin-a-06-s801-T0.json) | 2 / 0.0001 / 0 / — | 144 | 79 | 58.72 | [58.54](fair/evaluation/gin-a-06-s801-T0/report.json) | 0.1892 | 419.5 |
| [gin-a-06-s802-T0](fair/training/gin-a-06-s802-T0.json) | 2 / 0.0001 / 0 / — | 147 | 84 | 59.54 | [58.88](fair/evaluation/gin-a-06-s802-T0/report.json) | 0.1931 | 419.5 |
| [gin-a-06-s803-T0](fair/training/gin-a-06-s803-T0.json) | 2 / 0.0001 / 0 / — | 144 | 79 | 60.52 | [59.23](fair/evaluation/gin-a-06-s803-T0/report.json) | 0.1923 | 419.5 |
| [gin-a-06-s804-T0](fair/training/gin-a-06-s804-T0.json) | 2 / 0.0001 / 0 / — | 145 | 79 | 59.46 | [59.00](fair/evaluation/gin-a-06-s804-T0/report.json) | 0.1875 | 419.5 |
| [gin-a-06-s805-T0](fair/training/gin-a-06-s805-T0.json) | 2 / 0.0001 / 0 / — | 137 | 76 | 59.66 | [58.27](fair/evaluation/gin-a-06-s805-T0/report.json) | 0.1462 | 419.6 |
| [gin-a-06-s806-T0](fair/training/gin-a-06-s806-T0.json) | 2 / 0.0001 / 0 / — | 164 | 100 | 59.78 | [58.96](fair/evaluation/gin-a-06-s806-T0/report.json) | 0.1815 | 419.6 |
| [gin-a-07-s701-T0](fair/training/gin-a-07-s701-T0.json) | 4 / 0.0001 / 0 / — | 132 | 69 | 59.18 | 未测试 | 0.1477 | 419.6 |
| [gin-a-08-s701-T0](fair/training/gin-a-08-s701-T0.json) | 1 / 0.001 / 0 / — | 141 | 120 | 58.26 | 未测试 | 0.1573 | 419.6 |
| [gin-a-09-s701-T0](fair/training/gin-a-09-s701-T0.json) | 0.5 / 0.001 / 0 / — | 123 | 112 | 48.18 | 未测试 | 0.1374 | 419.6 |
| [gin-a-10-s701-T0](fair/training/gin-a-10-s701-T0.json) | 2 / 0.001 / 0 / — | 145 | 79 | 59.28 | 未测试 | 0.1618 | 419.6 |
| [gin-a-11-s701-T0](fair/training/gin-a-11-s701-T0.json) | 4 / 0.001 / 0 / — | 157 | 115 | 59.64 | 未测试 | 0.1748 | 419.6 |
| [gin-a-12-s701-T0](fair/training/gin-a-12-s701-T0.json) | 0.75 / 0 / 0 / — | 119 | 112 | 49.32 | 未测试 | 0.1328 | 419.6 |
| [gin-a-13-s701-T0](fair/training/gin-a-13-s701-T0.json) | 1.5 / 0 / 0 / — | 154 | 91 | 58.84 | 未测试 | 0.1731 | 419.6 |
| [gin-a-14-s701-T0](fair/training/gin-a-14-s701-T0.json) | 3 / 0 / 0 / — | 136 | 68 | 59.82 | 未测试 | 0.1516 | 419.6 |
| [gin-a-15-s701-T0](fair/training/gin-a-15-s701-T0.json) | 6 / 0 / 0 / — | 146 | 58 | 58.60 | 未测试 | 0.1642 | 419.6 |
| [gin-a-16-s701-T0](fair/training/gin-a-16-s701-T0.json) | 0.75 / 1e-05 / 0 / — | 164 | 163 | 50.04 | 未测试 | 0.1827 | 419.6 |
| [gin-a-17-s701-T0](fair/training/gin-a-17-s701-T0.json) | 1.5 / 1e-05 / 0 / — | 149 | 78 | 59.52 | 未测试 | 0.1684 | 419.6 |
| [gin-a-18-s701-T0](fair/training/gin-a-18-s701-T0.json) | 3 / 1e-05 / 0 / — | 152 | 64 | 59.68 | 未测试 | 0.1673 | 419.6 |
| [gin-a-19-s701-T0](fair/training/gin-a-19-s701-T0.json) | 6 / 1e-05 / 0 / — | 134 | 58 | 59.08 | 未测试 | 0.1528 | 419.6 |
| [gin-a-20-s701-T0](fair/training/gin-a-20-s701-T0.json) | 0.75 / 0.0005 / 0 / — | 146 | 141 | 51.26 | 未测试 | 0.1650 | 419.6 |
| [gin-a-21-s701-T0](fair/training/gin-a-21-s701-T0.json) | 1.5 / 0.0005 / 0 / — | 154 | 92 | 60.22 | 未测试 | 0.1735 | 419.6 |
| [gin-a-22-s701-T0](fair/training/gin-a-22-s701-T0.json) | 3 / 0.0005 / 0 / — | 133 | 71 | 60.76 | 未测试 | 0.1486 | 419.6 |
| [gin-a-22-s702-T0](fair/training/gin-a-22-s702-T0.json) | 3 / 0.0005 / 0 / — | 146 | 104 | 58.92 | 未测试 | 0.1682 | 419.5 |
| [gin-a-23-s701-T0](fair/training/gin-a-23-s701-T0.json) | 6 / 0.0005 / 0 / — | 160 | 95 | 60.50 | 未测试 | 0.1808 | 419.6 |
| [gin-a-23-s702-T0](fair/training/gin-a-23-s702-T0.json) | 6 / 0.0005 / 0 / — | 143 | 107 | 60.14 | 未测试 | 0.1650 | 419.5 |
| [gin-a-23-s801-T0](fair/training/gin-a-23-s801-T0.json) | 6 / 0.0005 / 0 / — | 177 | 122 | 60.46 | [58.52](fair/evaluation/gin-a-23-s801-T0/report.json) | 0.2062 | 419.5 |
| [gin-a-23-s802-T0](fair/training/gin-a-23-s802-T0.json) | 6 / 0.0005 / 0 / — | 159 | 116 | 58.26 | [56.52](fair/evaluation/gin-a-23-s802-T0/report.json) | 0.1855 | 419.5 |
| [gin-a-23-s803-T0](fair/training/gin-a-23-s803-T0.json) | 6 / 0.0005 / 0 / — | 204 | 148 | 59.50 | [58.18](fair/evaluation/gin-a-23-s803-T0/report.json) | 0.2283 | 419.6 |
| [gin-a-23-s804-T0](fair/training/gin-a-23-s804-T0.json) | 6 / 0.0005 / 0 / — | 175 | 125 | 59.18 | [58.34](fair/evaluation/gin-a-23-s804-T0/report.json) | 0.2035 | 419.5 |
| [gin-a-23-s805-T0](fair/training/gin-a-23-s805-T0.json) | 6 / 0.0005 / 0 / — | 146 | 85 | 60.46 | [58.50](fair/evaluation/gin-a-23-s805-T0/report.json) | 0.1088 | 419.6 |
| [gin-a-23-s806-T0](fair/training/gin-a-23-s806-T0.json) | 6 / 0.0005 / 0 / — | 180 | 146 | 61.12 | [59.18](fair/evaluation/gin-a-23-s806-T0/report.json) | 0.1339 | 419.6 |
| [gin-s-00-s701-T8](fair/training/gin-s-00-s701-T8.json) | 1 / 0 / 0 / 1 | 188 | 148 | 57.60 | 未测试 | 0.3039 | 3218.1 |
| [gin-s-01-s701-T8](fair/training/gin-s-01-s701-T8.json) | 1 / 0 / 0 / 2 | 158 | 121 | 60.98 | 未测试 | 0.2566 | 3218.1 |
| [gin-s-02-s701-T8](fair/training/gin-s-02-s701-T8.json) | 1 / 0 / 0 / 4 | 185 | 176 | 63.12 | 未测试 | 0.3006 | 3218.1 |
| [gin-s-02-s702-T8](fair/training/gin-s-02-s702-T8.json) | 1 / 0 / 0 / 4 | 164 | 138 | 61.96 | 未测试 | 0.2669 | 3217.8 |
| [gin-s-03-s701-T8](fair/training/gin-s-03-s701-T8.json) | 4 / 0 / 0 / 1 | 156 | 106 | 57.70 | 未测试 | 0.2535 | 3218.1 |
| [gin-s-04-s701-T8](fair/training/gin-s-04-s701-T8.json) | 4 / 0 / 0 / 2 | 135 | 86 | 60.72 | 未测试 | 0.2194 | 3218.1 |
| [gin-s-05-s701-T8](fair/training/gin-s-05-s701-T8.json) | 4 / 0 / 0 / 4 | 149 | 136 | 63.36 | 未测试 | 0.2422 | 3218.1 |
| [gin-s-05-s702-T8](fair/training/gin-s-05-s702-T8.json) | 4 / 0 / 0 / 4 | 131 | 93 | 62.00 | 未测试 | 0.2119 | 3217.8 |
| [gin-s-05-s801-T16](fair/training/gin-s-05-s801-T16.json) | 4 / 0 / 0 / 4 | 192 | 169 | 57.24 | [55.89](fair/evaluation/gin-s-05-s801-T16/report.json) | 0.6706 | 6164.3 |
| [gin-s-05-s801-T4](fair/training/gin-s-05-s801-T4.json) | 4 / 0 / 0 / 4 | 140 | 135 | 61.10 | [59.60](fair/evaluation/gin-s-05-s801-T4/report.json) | 0.1585 | 1717.8 |
| [gin-s-05-s801-T8](fair/training/gin-s-05-s801-T8.json) | 4 / 0 / 0 / 4 | 150 | 135 | 63.64 | [62.12](fair/evaluation/gin-s-05-s801-T8/report.json) | 0.2653 | 3217.8 |
| [gin-s-05-s802-T16](fair/training/gin-s-05-s802-T16.json) | 4 / 0 / 0 / 4 | 173 | 162 | 58.74 | [57.51](fair/evaluation/gin-s-05-s802-T16/report.json) | 0.7060 | 6166.6 |
| [gin-s-05-s802-T4](fair/training/gin-s-05-s802-T4.json) | 4 / 0 / 0 / 4 | 137 | 87 | 60.48 | [59.22](fair/evaluation/gin-s-05-s802-T4/report.json) | 0.1610 | 1721.1 |
| [gin-s-05-s802-T8](fair/training/gin-s-05-s802-T8.json) | 4 / 0 / 0 / 4 | 148 | 116 | 63.66 | [62.45](fair/evaluation/gin-s-05-s802-T8/report.json) | 0.2635 | 3218.7 |
| [gin-s-05-s803-T8](fair/training/gin-s-05-s803-T8.json) | 4 / 0 / 0 / 4 | 154 | 153 | 63.30 | [61.97](fair/evaluation/gin-s-05-s803-T8/report.json) | 0.2930 | 3217.8 |
| [gin-s-05-s804-T8](fair/training/gin-s-05-s804-T8.json) | 4 / 0 / 0 / 4 | 153 | 130 | 63.18 | [62.20](fair/evaluation/gin-s-05-s804-T8/report.json) | 0.3093 | 3218.6 |
| [gin-s-05-s805-T8](fair/training/gin-s-05-s805-T8.json) | 4 / 0 / 0 / 4 | 169 | 128 | 63.30 | [61.99](fair/evaluation/gin-s-05-s805-T8/report.json) | 0.3628 | 3219.4 |
| [gin-s-05-s806-T8](fair/training/gin-s-05-s806-T8.json) | 4 / 0 / 0 / 4 | 156 | 101 | 63.88 | [61.96](fair/evaluation/gin-s-05-s806-T8/report.json) | 0.2773 | 3218.2 |
| [gin-s-06-s701-T8](fair/training/gin-s-06-s701-T8.json) | 1 / 0.0001 / 0 / 1 | 193 | 191 | 57.78 | 未测试 | 0.3138 | 3218.1 |
| [gin-s-07-s701-T8](fair/training/gin-s-07-s701-T8.json) | 1 / 0.0001 / 0 / 2 | 146 | 112 | 61.50 | 未测试 | 0.2375 | 3218.1 |
| [gin-s-08-s701-T8](fair/training/gin-s-08-s701-T8.json) | 1 / 0.0001 / 0 / 4 | 182 | 155 | 62.42 | 未测试 | 0.2960 | 3218.1 |
| [gin-s-09-s701-T8](fair/training/gin-s-09-s701-T8.json) | 4 / 0.0001 / 0 / 1 | 151 | 117 | 59.42 | 未测试 | 0.2453 | 3218.1 |
| [gin-s-10-s701-T8](fair/training/gin-s-10-s701-T8.json) | 4 / 0.0001 / 0 / 2 | 152 | 111 | 61.20 | 未测试 | 0.2470 | 3218.1 |
| [gin-s-11-s701-T8](fair/training/gin-s-11-s701-T8.json) | 4 / 0.0001 / 0 / 4 | 147 | 103 | 62.52 | 未测试 | 0.2391 | 3218.1 |
| [plus-a-00-s701-T0](fair/training/plus-a-00-s701-T0.json) | 1 / 1e-05 / 0.05 / — | 50 | 49 | 68.14 | 未测试 | 0.4343 | 47.2 |
| [plus-a-00-s702-T0](fair/training/plus-a-00-s702-T0.json) | 1 / 1e-05 / 0.05 / — | 200 | 200 | 70.72 | 未测试 | 1.5146 | 47.2 |
| [plus-a-00-s801-T0](fair/training/plus-a-00-s801-T0.json) | 1 / 1e-05 / 0.05 / — | 200 | 181 | 70.58 | [68.94](fair/evaluation/plus-a-00-s801-T0/report.json) | 1.5149 | 47.1 |
| [plus-a-00-s802-T0](fair/training/plus-a-00-s802-T0.json) | 1 / 1e-05 / 0.05 / — | 200 | 170 | 71.10 | [68.92](fair/evaluation/plus-a-00-s802-T0/report.json) | 1.5147 | 47.2 |
| [plus-a-00-s803-T0](fair/training/plus-a-00-s803-T0.json) | 1 / 1e-05 / 0.05 / — | 200 | 184 | 70.18 | [68.53](fair/evaluation/plus-a-00-s803-T0/report.json) | 1.5209 | 47.3 |
| [plus-a-00-s804-T0](fair/training/plus-a-00-s804-T0.json) | 1 / 1e-05 / 0.05 / — | 200 | 170 | 70.20 | [69.20](fair/evaluation/plus-a-00-s804-T0/report.json) | 1.5145 | 47.2 |
| [plus-a-00-s805-T0](fair/training/plus-a-00-s805-T0.json) | 1 / 1e-05 / 0.05 / — | 200 | 190 | 70.08 | [68.25](fair/evaluation/plus-a-00-s805-T0/report.json) | 1.5146 | 47.3 |
| [plus-a-01-s701-T0](fair/training/plus-a-01-s701-T0.json) | 0.5 / 1e-05 / 0.05 / — | 50 | 45 | 67.24 | 未测试 | 0.4343 | 47.2 |
| [plus-a-02-s701-T0](fair/training/plus-a-02-s701-T0.json) | 2 / 1e-05 / 0.05 / — | 50 | 50 | 64.18 | 未测试 | 0.4344 | 47.2 |
| [plus-a-03-s701-T0](fair/training/plus-a-03-s701-T0.json) | 1 / 1e-05 / 0 / — | 50 | 39 | 67.20 | 未测试 | 0.4345 | 41.0 |
| [plus-a-04-s701-T0](fair/training/plus-a-04-s701-T0.json) | 1 / 1e-05 / 0.1 / — | 50 | 50 | 67.26 | 未测试 | 0.4343 | 47.2 |
| [plus-a-05-s701-T0](fair/training/plus-a-05-s701-T0.json) | 1 / 0.0001 / 0.05 / — | 50 | 50 | 68.62 | 未测试 | 0.4344 | 47.2 |
| [plus-a-05-s702-T0](fair/training/plus-a-05-s702-T0.json) | 1 / 0.0001 / 0.05 / — | 200 | 198 | 70.36 | 未测试 | 1.5146 | 47.2 |
| [plus-a-06-s701-T0](fair/training/plus-a-06-s701-T0.json) | 0.75 / 0 / 0.05 / — | 50 | 46 | 67.86 | 未测试 | 0.4344 | 47.2 |
| [plus-a-07-s701-T0](fair/training/plus-a-07-s701-T0.json) | 1.5 / 1e-05 / 0.1 / — | 50 | 43 | 65.92 | 未测试 | 0.4343 | 47.2 |
| [plus-s-00-s701-T8](fair/training/plus-s-00-s701-T8.json) | 1 / 1e-05 / 0.05 / 1 | 50 | 45 | 64.20 | 未测试 | 0.8976 | 364.1 |
| [plus-s-00-s801-T8](fair/training/plus-s-00-s801-T8.json) | 1 / 1e-05 / 0.05 / 1 | 200 | 194 | 66.74 | [65.47](fair/evaluation/plus-s-00-s801-T8/report.json) | 3.2720 | 363.2 |
| [plus-s-00-s802-T8](fair/training/plus-s-00-s802-T8.json) | 1 / 1e-05 / 0.05 / 1 | 200 | 190 | 66.40 | [65.21](fair/evaluation/plus-s-00-s802-T8/report.json) | 3.1785 | 364.3 |
| [plus-s-00-s803-T8](fair/training/plus-s-00-s803-T8.json) | 1 / 1e-05 / 0.05 / 1 | 200 | 181 | 66.84 | [65.14](fair/evaluation/plus-s-00-s803-T8/report.json) | 3.0489 | 365.5 |
| [plus-s-00-s804-T8](fair/training/plus-s-00-s804-T8.json) | 1 / 1e-05 / 0.05 / 1 | 200 | 199 | 67.26 | [64.75](fair/evaluation/plus-s-00-s804-T8/report.json) | 3.1750 | 363.9 |
| [plus-s-00-s805-T8](fair/training/plus-s-00-s805-T8.json) | 1 / 1e-05 / 0.05 / 1 | 200 | 195 | 66.28 | [64.65](fair/evaluation/plus-s-00-s805-T8/report.json) | 3.1286 | 365.0 |
| [plus-s-01-s701-T8](fair/training/plus-s-01-s701-T8.json) | 0.5 / 1e-05 / 0.05 / 1 | 50 | 41 | 63.28 | 未测试 | 0.9012 | 364.1 |
| [plus-s-02-s701-T8](fair/training/plus-s-02-s701-T8.json) | 2 / 1e-05 / 0.05 / 1 | 50 | 45 | 61.42 | 未测试 | 0.8927 | 364.1 |
| [plus-s-03-s701-T8](fair/training/plus-s-03-s701-T8.json) | 1 / 1e-05 / 0 / 1 | 50 | 49 | 64.60 | 未测试 | 0.8959 | 364.1 |
| [plus-s-04-s701-T8](fair/training/plus-s-04-s701-T8.json) | 1 / 1e-05 / 0.1 / 1 | 50 | 50 | 63.78 | 未测试 | 0.8928 | 364.1 |
| [plus-s-05-s701-T8](fair/training/plus-s-05-s701-T8.json) | 1 / 0.0001 / 0.05 / 1 | 50 | 48 | 64.66 | 未测试 | 0.8988 | 364.1 |
| [plus-s-05-s702-T8](fair/training/plus-s-05-s702-T8.json) | 1 / 0.0001 / 0.05 / 1 | 200 | 196 | 66.78 | 未测试 | 3.0655 | 363.9 |
| [plus-s-06-s701-T8](fair/training/plus-s-06-s701-T8.json) | 1 / 1e-05 / 0.05 / 0.5 | 50 | 44 | 63.28 | 未测试 | 0.9075 | 364.1 |
| [plus-s-07-s701-T8](fair/training/plus-s-07-s701-T8.json) | 1 / 1e-05 / 0.05 / 2 | 50 | 49 | 65.00 | 未测试 | 0.8949 | 364.1 |
| [plus-s-07-s702-T8](fair/training/plus-s-07-s702-T8.json) | 1 / 1e-05 / 0.05 / 2 | 200 | 152 | 67.00 | 未测试 | 3.1688 | 363.9 |
| [plus-s-07-s801-T16](fair/training/plus-s-07-s801-T16.json) | 1 / 1e-05 / 0.05 / 2 | 200 | 194 | 68.12 | [66.53](fair/evaluation/plus-s-07-s801-T16/report.json) | 3.9825 | 675.6 |
| [plus-s-07-s801-T4](fair/training/plus-s-07-s801-T4.json) | 1 / 1e-05 / 0.05 / 2 | 200 | 195 | 66.32 | [64.94](fair/evaluation/plus-s-07-s801-T4/report.json) | 3.2162 | 208.2 |
| [plus-s-07-s801-T8](fair/training/plus-s-07-s801-T8.json) | 1 / 1e-05 / 0.05 / 2 | 200 | 169 | 67.46 | [65.85](fair/evaluation/plus-s-07-s801-T8/report.json) | 3.9832 | 363.2 |
| [plus-s-07-s802-T16](fair/training/plus-s-07-s802-T16.json) | 1 / 1e-05 / 0.05 / 2 | 200 | 181 | 68.06 | [65.97](fair/evaluation/plus-s-07-s802-T16/report.json) | 3.9678 | 677.6 |
| [plus-s-07-s802-T4](fair/training/plus-s-07-s802-T4.json) | 1 / 1e-05 / 0.05 / 2 | 200 | 200 | 66.50 | [64.44](fair/evaluation/plus-s-07-s802-T4/report.json) | 3.6587 | 208.5 |
| [plus-s-07-s802-T8](fair/training/plus-s-07-s802-T8.json) | 1 / 1e-05 / 0.05 / 2 | 200 | 197 | 67.60 | [66.26](fair/evaluation/plus-s-07-s802-T8/report.json) | 3.9800 | 364.3 |
| [plus-s-07-s803-T8](fair/training/plus-s-07-s803-T8.json) | 1 / 1e-05 / 0.05 / 2 | 200 | 176 | 67.60 | [66.15](fair/evaluation/plus-s-07-s803-T8/report.json) | 3.9792 | 365.5 |
| [plus-s-07-s804-T8](fair/training/plus-s-07-s804-T8.json) | 1 / 1e-05 / 0.05 / 2 | 200 | 170 | 68.00 | [66.16](fair/evaluation/plus-s-07-s804-T8/report.json) | 3.9669 | 363.9 |
| [plus-s-07-s805-T8](fair/training/plus-s-07-s805-T8.json) | 1 / 1e-05 / 0.05 / 2 | 200 | 177 | 67.00 | [66.07](fair/evaluation/plus-s-07-s805-T8/report.json) | 3.9669 | 365.0 |
