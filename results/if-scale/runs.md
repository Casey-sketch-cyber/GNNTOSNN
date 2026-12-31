# 每个训练编号的选轮、损失和准确率

[结论](summary.md) · [逐项比较](tables.md) · [指标说明](REPRODUCE.md)

每个编号独立训练，奇数在物理卡 0，偶数在物理卡 1。选轮取第一次达到最高验证正确数的轮次。降率列是首次**使用**较小学习率的轮次，若无则记“无”。损失分别为当轮训练和验证交叉熵。F、V、U 的单位均为 %。点击编号核对训练记录，点击分数核对同卡重载或单次留出凭据。

## gcn-A

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gcn-A-s1011.json)|186|154|43|2.04325 / 1.96000|1.00176 / 1.23696|[65.1343](records/reload/response-gcn-A-s1011.json)|[57.0400](records/reload/response-gcn-A-s1011.json)|[55.3400](records/holdout/response-gcn-A-s1011.json)|
|[1012](records/training/response-gcn-A-s1012.json)|164|129|34|2.06116 / 1.99355|1.07719 / 1.24980|[62.0657](records/reload/response-gcn-A-s1012.json)|[56.0800](records/reload/response-gcn-A-s1012.json)|[53.6400](records/holdout/response-gcn-A-s1012.json)|
|[1013](records/training/response-gcn-A-s1013.json)|164|105|37|2.05314 / 1.94144|1.06259 / 1.24157|[62.8857](records/reload/response-gcn-A-s1013.json)|[56.8200](records/reload/response-gcn-A-s1013.json)|[54.4600](records/holdout/response-gcn-A-s1013.json)|
|[1014](records/training/response-gcn-A-s1014.json)|168|123|31|2.04274 / 1.96853|1.09262 / 1.25416|[61.3514](records/reload/response-gcn-A-s1014.json)|[56.6200](records/reload/response-gcn-A-s1014.json)|[54.2000](records/holdout/response-gcn-A-s1014.json)|
|[1015](records/training/response-gcn-A-s1015.json)|176|141|46|2.05486 / 1.96567|0.99760 / 1.22537|[65.1514](records/reload/response-gcn-A-s1015.json)|[57.6400](records/reload/response-gcn-A-s1015.json)|[55.3200](records/holdout/response-gcn-A-s1015.json)|
|[1016](records/training/response-gcn-A-s1016.json)|163|155|34|2.05380 / 2.01197|1.07333 / 1.24125|[62.0400](records/reload/response-gcn-A-s1016.json)|[56.7600](records/reload/response-gcn-A-s1016.json)|[54.8200](records/holdout/response-gcn-A-s1016.json)|
|[1017](records/training/response-gcn-A-s1017.json)|172|166|48|2.06724 / 2.06664|1.04256 / 1.23003|[63.1914](records/reload/response-gcn-A-s1017.json)|[57.3200](records/reload/response-gcn-A-s1017.json)|[55.2800](records/holdout/response-gcn-A-s1017.json)|
|[1018](records/training/response-gcn-A-s1018.json)|182|136|55|2.06667 / 2.07167|1.01244 / 1.23856|[64.8114](records/reload/response-gcn-A-s1018.json)|[57.3800](records/reload/response-gcn-A-s1018.json)|[55.1000](records/holdout/response-gcn-A-s1018.json)|

## gin-A

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gin-A-s1011.json)|136|90|43|16.66461 / 3.36380|0.83297 / 1.16360|[71.6543](records/reload/response-gin-A-s1011.json)|[61.6200](records/reload/response-gin-A-s1011.json)|[59.3200](records/holdout/response-gin-A-s1011.json)|
|[1012](records/training/response-gin-A-s1012.json)|169|140|61|12.71799 / 3.42121|0.79532 / 1.15763|[72.5114](records/reload/response-gin-A-s1012.json)|[61.8200](records/reload/response-gin-A-s1012.json)|[59.9400](records/holdout/response-gin-A-s1012.json)|
|[1013](records/training/response-gin-A-s1013.json)|162|116|55|15.06141 / 4.17518|0.76797 / 1.14892|[73.8657](records/reload/response-gin-A-s1013.json)|[61.7400](records/reload/response-gin-A-s1013.json)|[60.6800](records/holdout/response-gin-A-s1013.json)|
|[1014](records/training/response-gin-A-s1014.json)|140|73|39|17.30499 / 4.81331|0.88903 / 1.15919|[69.8029](records/reload/response-gin-A-s1014.json)|[61.8600](records/reload/response-gin-A-s1014.json)|[59.4600](records/holdout/response-gin-A-s1014.json)|
|[1015](records/training/response-gin-A-s1015.json)|140|129|41|14.48524 / 3.64660|0.78729 / 1.16240|[73.2257](records/reload/response-gin-A-s1015.json)|[61.8400](records/reload/response-gin-A-s1015.json)|[59.6800](records/holdout/response-gin-A-s1015.json)|
|[1016](records/training/response-gin-A-s1016.json)|142|133|36|14.48833 / 5.07189|0.75657 / 1.16000|[74.2657](records/reload/response-gin-A-s1016.json)|[61.9600](records/reload/response-gin-A-s1016.json)|[60.4800](records/holdout/response-gin-A-s1016.json)|
|[1017](records/training/response-gin-A-s1017.json)|139|134|44|16.48285 / 8.53829|0.75665 / 1.15691|[74.3457](records/reload/response-gin-A-s1017.json)|[62.3800](records/reload/response-gin-A-s1017.json)|[60.3200](records/holdout/response-gin-A-s1017.json)|
|[1018](records/training/response-gin-A-s1018.json)|141|126|37|16.51668 / 5.82993|0.80938 / 1.16438|[72.1600](records/reload/response-gin-A-s1018.json)|[60.8000](records/reload/response-gin-A-s1018.json)|[59.5600](records/holdout/response-gin-A-s1018.json)|

## gcn-B

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gcn-B-s1011.json)|272|230|67|2.26363 / 2.23311|1.12956 / 1.32159|[61.7000](records/reload/response-gcn-B-s1011.json)|[54.4000](records/reload/response-gcn-B-s1011.json)|[52.1600](records/holdout/response-gcn-B-s1011.json)|
|[1012](records/training/response-gcn-B-s1012.json)|271|268|92|2.26349 / 2.22159|1.05041 / 1.31059|[64.5714](records/reload/response-gcn-B-s1012.json)|[55.0000](records/reload/response-gcn-B-s1012.json)|[52.8800](records/holdout/response-gcn-B-s1012.json)|
|[1013](records/training/response-gcn-B-s1013.json)|258|175|91|2.26297 / 2.21780|1.04578 / 1.30636|[64.7714](records/reload/response-gcn-B-s1013.json)|[55.1600](records/reload/response-gcn-B-s1013.json)|[53.9600](records/holdout/response-gcn-B-s1013.json)|
|[1014](records/training/response-gcn-B-s1014.json)|226|214|106|2.26223 / 2.23744|1.06168 / 1.30406|[64.2714](records/reload/response-gcn-B-s1014.json)|[54.7400](records/reload/response-gcn-B-s1014.json)|[53.3400](records/holdout/response-gcn-B-s1014.json)|
|[1015](records/training/response-gcn-B-s1015.json)|230|219|81|2.26295 / 2.22904|1.06948 / 1.30810|[63.8886](records/reload/response-gcn-B-s1015.json)|[54.9000](records/reload/response-gcn-B-s1015.json)|[52.6600](records/holdout/response-gcn-B-s1015.json)|
|[1016](records/training/response-gcn-B-s1016.json)|234|223|84|2.26266 / 2.21841|1.09074 / 1.30660|[62.8743](records/reload/response-gcn-B-s1016.json)|[54.1600](records/reload/response-gcn-B-s1016.json)|[52.4000](records/holdout/response-gcn-B-s1016.json)|
|[1017](records/training/response-gcn-B-s1017.json)|301|266|133|2.26620 / 2.22512|0.93981 / 1.25771|[69.0343](records/reload/response-gcn-B-s1017.json)|[57.1200](records/reload/response-gcn-B-s1017.json)|[53.2200](records/holdout/response-gcn-B-s1017.json)|
|[1018](records/training/response-gcn-B-s1018.json)|245|234|93|2.26377 / 2.22097|1.00335 / 1.27784|[66.7429](records/reload/response-gcn-B-s1018.json)|[55.9800](records/reload/response-gcn-B-s1018.json)|[54.4400](records/holdout/response-gcn-B-s1018.json)|

## gin-B

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gin-B-s1011.json)|143|78|55|1.89522 / 1.79837|0.58672 / 1.07759|[81.5086](records/reload/response-gin-B-s1011.json)|[64.4600](records/reload/response-gin-B-s1011.json)|[63.1800](records/holdout/response-gin-B-s1011.json)|
|[1012](records/training/response-gin-B-s1012.json)|154|129|66|1.88687 / 1.77582|0.47627 / 1.13621|[85.3971](records/reload/response-gin-B-s1012.json)|[64.5800](records/reload/response-gin-B-s1012.json)|[63.3200](records/holdout/response-gin-B-s1012.json)|
|[1013](records/training/response-gin-B-s1013.json)|140|65|49|1.90045 / 1.83310|0.65519 / 1.05867|[78.8714](records/reload/response-gin-B-s1013.json)|[64.4400](records/reload/response-gin-B-s1013.json)|[63.0000](records/holdout/response-gin-B-s1013.json)|
|[1014](records/training/response-gin-B-s1014.json)|126|105|37|1.89424 / 1.88180|0.60343 / 1.08452|[80.4657](records/reload/response-gin-B-s1014.json)|[63.6000](records/reload/response-gin-B-s1014.json)|[62.1800](records/holdout/response-gin-B-s1014.json)|
|[1015](records/training/response-gin-B-s1015.json)|145|94|57|1.89261 / 1.79035|0.51482 / 1.12083|[84.1971](records/reload/response-gin-B-s1015.json)|[64.2200](records/reload/response-gin-B-s1015.json)|[62.7600](records/holdout/response-gin-B-s1015.json)|
|[1016](records/training/response-gin-B-s1016.json)|140|64|50|1.88920 / 1.73383|0.67122 / 1.06824|[78.4371](records/reload/response-gin-B-s1016.json)|[64.2600](records/reload/response-gin-B-s1016.json)|[62.4600](records/holdout/response-gin-B-s1016.json)|
|[1017](records/training/response-gin-B-s1017.json)|152|81|62|1.89628 / 1.76860|0.58488 / 1.10046|[81.0829](records/reload/response-gin-B-s1017.json)|[63.8000](records/reload/response-gin-B-s1017.json)|[63.6200](records/holdout/response-gin-B-s1017.json)|
|[1018](records/training/response-gin-B-s1018.json)|130|101|37|1.90461 / 1.76248|0.59077 / 1.06486|[80.9171](records/reload/response-gin-B-s1018.json)|[64.5000](records/reload/response-gin-B-s1018.json)|[62.6000](records/holdout/response-gin-B-s1018.json)|

## gcn-X2

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gcn-X2-s1011.json)|191|149|50|2.02672 / 1.91003|1.00762 / 1.25220|[64.5857](records/reload/response-gcn-X2-s1011.json)|[56.8000](records/reload/response-gcn-X2-s1011.json)|[54.3200](records/holdout/response-gcn-X2-s1011.json)|
|[1012](records/training/response-gcn-X2-s1012.json)|170|167|41|2.02950 / 1.92526|1.02433 / 1.24328|[63.8114](records/reload/response-gcn-X2-s1012.json)|[56.8400](records/reload/response-gcn-X2-s1012.json)|[54.8200](records/holdout/response-gcn-X2-s1012.json)|
|[1013](records/training/response-gcn-X2-s1013.json)|166|143|45|2.04254 / 1.92513|1.04972 / 1.24394|[62.8057](records/reload/response-gcn-X2-s1013.json)|[56.1400](records/reload/response-gcn-X2-s1013.json)|[53.4200](records/holdout/response-gcn-X2-s1013.json)|
|[1014](records/training/response-gcn-X2-s1014.json)|186|141|63|2.02309 / 1.95820|0.98843 / 1.26223|[65.4543](records/reload/response-gcn-X2-s1014.json)|[57.0400](records/reload/response-gcn-X2-s1014.json)|[54.5400](records/holdout/response-gcn-X2-s1014.json)|
|[1015](records/training/response-gcn-X2-s1015.json)|191|160|46|2.02674 / 1.94608|0.96882 / 1.25623|[66.2429](records/reload/response-gcn-X2-s1015.json)|[57.4200](records/reload/response-gcn-X2-s1015.json)|[55.4200](records/holdout/response-gcn-X2-s1015.json)|
|[1016](records/training/response-gcn-X2-s1016.json)|171|157|67|2.03878 / 1.96571|1.02143 / 1.23696|[63.7771](records/reload/response-gcn-X2-s1016.json)|[57.0400](records/reload/response-gcn-X2-s1016.json)|[54.7400](records/holdout/response-gcn-X2-s1016.json)|
|[1017](records/training/response-gcn-X2-s1017.json)|144|124|27|2.03992 / 1.96016|1.09498 / 1.26005|[61.1371](records/reload/response-gcn-X2-s1017.json)|[56.1200](records/reload/response-gcn-X2-s1017.json)|[53.8400](records/holdout/response-gcn-X2-s1017.json)|
|[1018](records/training/response-gcn-X2-s1018.json)|187|185|30|2.03803 / 1.97664|1.06490 / 1.26167|[62.4429](records/reload/response-gcn-X2-s1018.json)|[56.2000](records/reload/response-gcn-X2-s1018.json)|[53.9000](records/holdout/response-gcn-X2-s1018.json)|

## gcn-X8

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gcn-X8-s1011.json)|173|145|55|2.02355 / 1.93369|1.03240 / 1.25658|[63.5171](records/reload/response-gcn-X8-s1011.json)|[56.5800](records/reload/response-gcn-X8-s1011.json)|[53.8600](records/holdout/response-gcn-X8-s1011.json)|
|[1012](records/training/response-gcn-X8-s1012.json)|185|157|51|2.03090 / 1.90562|1.04137 / 1.25088|[63.0486](records/reload/response-gcn-X8-s1012.json)|[56.6200](records/reload/response-gcn-X8-s1012.json)|[54.4800](records/holdout/response-gcn-X8-s1012.json)|
|[1013](records/training/response-gcn-X8-s1013.json)|165|154|53|2.03166 / 1.95915|1.04930 / 1.24321|[63.1029](records/reload/response-gcn-X8-s1013.json)|[57.0400](records/reload/response-gcn-X8-s1013.json)|[54.0600](records/holdout/response-gcn-X8-s1013.json)|
|[1014](records/training/response-gcn-X8-s1014.json)|181|161|36|2.03159 / 1.96834|1.05924 / 1.27208|[62.5686](records/reload/response-gcn-X8-s1014.json)|[56.3000](records/reload/response-gcn-X8-s1014.json)|[53.9200](records/holdout/response-gcn-X8-s1014.json)|
|[1015](records/training/response-gcn-X8-s1015.json)|169|140|45|2.01893 / 1.88574|1.09605 / 1.25849|[61.0486](records/reload/response-gcn-X8-s1015.json)|[55.8800](records/reload/response-gcn-X8-s1015.json)|[53.6800](records/holdout/response-gcn-X8-s1015.json)|
|[1016](records/training/response-gcn-X8-s1016.json)|171|133|44|2.03379 / 1.95361|1.08522 / 1.26511|[61.6029](records/reload/response-gcn-X8-s1016.json)|[55.4200](records/reload/response-gcn-X8-s1016.json)|[52.9200](records/holdout/response-gcn-X8-s1016.json)|
|[1017](records/training/response-gcn-X8-s1017.json)|168|159|31|2.03074 / 1.93361|1.08235 / 1.28649|[61.6314](records/reload/response-gcn-X8-s1017.json)|[55.6200](records/reload/response-gcn-X8-s1017.json)|[52.8000](records/holdout/response-gcn-X8-s1017.json)|
|[1018](records/training/response-gcn-X8-s1018.json)|169|155|35|2.02866 / 1.91400|1.04916 / 1.25127|[62.6429](records/reload/response-gcn-X8-s1018.json)|[57.3400](records/reload/response-gcn-X8-s1018.json)|[53.8600](records/holdout/response-gcn-X8-s1018.json)|

## gcn-P

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gcn-P-s1011.json)|143|115|27|1.94114 / 1.93639|0.94877 / 1.21535|[71.2343](records/reload/response-gcn-P-s1011.json)|[58.4400](records/reload/response-gcn-P-s1011.json)|[56.0600](records/holdout/response-gcn-P-s1011.json)|
|[1012](records/training/response-gcn-P-s1012.json)|162|120|39|1.95784 / 1.91333|0.95329 / 1.17261|[71.0914](records/reload/response-gcn-P-s1012.json)|[59.7600](records/reload/response-gcn-P-s1012.json)|[55.6600](records/holdout/response-gcn-P-s1012.json)|
|[1013](records/training/response-gcn-P-s1013.json)|166|157|39|1.94759 / 1.92258|0.92419 / 1.19284|[72.0943](records/reload/response-gcn-P-s1013.json)|[59.3600](records/reload/response-gcn-P-s1013.json)|[57.1000](records/holdout/response-gcn-P-s1013.json)|
|[1014](records/training/response-gcn-P-s1014.json)|156|144|41|1.94489 / 1.90244|0.93761 / 1.20044|[71.9543](records/reload/response-gcn-P-s1014.json)|[58.7200](records/reload/response-gcn-P-s1014.json)|[57.1800](records/holdout/response-gcn-P-s1014.json)|
|[1015](records/training/response-gcn-P-s1015.json)|164|117|46|1.95069 / 1.93411|0.98930 / 1.19956|[69.4543](records/reload/response-gcn-P-s1015.json)|[58.5400](records/reload/response-gcn-P-s1015.json)|[56.7400](records/holdout/response-gcn-P-s1015.json)|
|[1016](records/training/response-gcn-P-s1016.json)|175|128|60|1.95728 / 2.02514|0.99428 / 1.18963|[68.9629](records/reload/response-gcn-P-s1016.json)|[59.0200](records/reload/response-gcn-P-s1016.json)|[56.9600](records/holdout/response-gcn-P-s1016.json)|
|[1017](records/training/response-gcn-P-s1017.json)|148|116|38|1.94928 / 1.87874|0.94932 / 1.17202|[71.1743](records/reload/response-gcn-P-s1017.json)|[59.4800](records/reload/response-gcn-P-s1017.json)|[57.2800](records/holdout/response-gcn-P-s1017.json)|
|[1018](records/training/response-gcn-P-s1018.json)|165|134|27|1.96154 / 1.91096|0.99053 / 1.19905|[69.6629](records/reload/response-gcn-P-s1018.json)|[58.3000](records/reload/response-gcn-P-s1018.json)|[57.0200](records/holdout/response-gcn-P-s1018.json)|

## gcn-P2

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gcn-P2-s1011.json)|166|143|51|1.94570 / 1.95410|0.93263 / 1.17967|[71.8629](records/reload/response-gcn-P2-s1011.json)|[59.6400](records/reload/response-gcn-P2-s1011.json)|[57.3600](records/holdout/response-gcn-P2-s1011.json)|
|[1012](records/training/response-gcn-P2-s1012.json)|162|133|37|1.95440 / 1.90918|0.93552 / 1.20110|[72.3057](records/reload/response-gcn-P2-s1012.json)|[58.8800](records/reload/response-gcn-P2-s1012.json)|[56.7400](records/holdout/response-gcn-P2-s1012.json)|
|[1013](records/training/response-gcn-P2-s1013.json)|173|130|45|1.95127 / 1.96014|0.90871 / 1.20628|[73.6686](records/reload/response-gcn-P2-s1013.json)|[58.6200](records/reload/response-gcn-P2-s1013.json)|[56.0200](records/holdout/response-gcn-P2-s1013.json)|
|[1014](records/training/response-gcn-P2-s1014.json)|149|104|26|1.93710 / 1.94141|0.95613 / 1.19930|[70.9629](records/reload/response-gcn-P2-s1014.json)|[59.0800](records/reload/response-gcn-P2-s1014.json)|[55.9800](records/holdout/response-gcn-P2-s1014.json)|
|[1015](records/training/response-gcn-P2-s1015.json)|154|110|48|1.94111 / 1.89676|0.98153 / 1.18462|[69.8057](records/reload/response-gcn-P2-s1015.json)|[58.7000](records/reload/response-gcn-P2-s1015.json)|[56.5000](records/holdout/response-gcn-P2-s1015.json)|
|[1016](records/training/response-gcn-P2-s1016.json)|151|116|40|1.95063 / 2.05446|0.99873 / 1.19640|[69.0571](records/reload/response-gcn-P2-s1016.json)|[58.9600](records/reload/response-gcn-P2-s1016.json)|[56.5200](records/holdout/response-gcn-P2-s1016.json)|
|[1017](records/training/response-gcn-P2-s1017.json)|144|133|23|1.94478 / 1.90892|0.95483 / 1.22357|[71.3914](records/reload/response-gcn-P2-s1017.json)|[57.8000](records/reload/response-gcn-P2-s1017.json)|[57.1200](records/holdout/response-gcn-P2-s1017.json)|
|[1018](records/training/response-gcn-P2-s1018.json)|155|143|41|1.94558 / 1.87036|0.98712 / 1.18592|[69.8800](records/reload/response-gcn-P2-s1018.json)|[58.7600](records/reload/response-gcn-P2-s1018.json)|[56.5600](records/holdout/response-gcn-P2-s1018.json)|

## gcn-P8

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gcn-P8-s1011.json)|177|129|31|1.98581 / 1.92722|0.92033 / 1.19959|[73.5800](records/reload/response-gcn-P8-s1011.json)|[59.4000](records/reload/response-gcn-P8-s1011.json)|[56.4400](records/holdout/response-gcn-P8-s1011.json)|
|[1012](records/training/response-gcn-P8-s1012.json)|155|128|37|1.99074 / 1.94805|0.91069 / 1.20926|[73.8800](records/reload/response-gcn-P8-s1012.json)|[59.1000](records/reload/response-gcn-P8-s1012.json)|[56.9200](records/holdout/response-gcn-P8-s1012.json)|
|[1013](records/training/response-gcn-P8-s1013.json)|173|133|64|1.97898 / 2.12656|0.97965 / 1.16045|[70.2771](records/reload/response-gcn-P8-s1013.json)|[60.0600](records/reload/response-gcn-P8-s1013.json)|[56.3400](records/holdout/response-gcn-P8-s1013.json)|
|[1014](records/training/response-gcn-P8-s1014.json)|164|155|47|1.96386 / 1.98842|0.91874 / 1.19036|[72.6200](records/reload/response-gcn-P8-s1014.json)|[59.0600](records/reload/response-gcn-P8-s1014.json)|[57.5000](records/holdout/response-gcn-P8-s1014.json)|
|[1015](records/training/response-gcn-P8-s1015.json)|169|168|30|1.98416 / 1.94526|0.90543 / 1.21749|[73.7343](records/reload/response-gcn-P8-s1015.json)|[58.8200](records/reload/response-gcn-P8-s1015.json)|[56.4600](records/holdout/response-gcn-P8-s1015.json)|
|[1016](records/training/response-gcn-P8-s1016.json)|197|170|83|1.97129 / 1.92614|0.92057 / 1.17545|[73.0229](records/reload/response-gcn-P8-s1016.json)|[59.7600](records/reload/response-gcn-P8-s1016.json)|[57.0400](records/holdout/response-gcn-P8-s1016.json)|
|[1017](records/training/response-gcn-P8-s1017.json)|186|182|64|1.96498 / 1.92801|0.89191 / 1.20531|[74.1486](records/reload/response-gcn-P8-s1017.json)|[58.6800](records/reload/response-gcn-P8-s1017.json)|[57.3200](records/holdout/response-gcn-P8-s1017.json)|
|[1018](records/training/response-gcn-P8-s1018.json)|166|161|49|1.97500 / 1.95488|0.97828 / 1.18484|[70.0171](records/reload/response-gcn-P8-s1018.json)|[58.8000](records/reload/response-gcn-P8-s1018.json)|[56.6400](records/holdout/response-gcn-P8-s1018.json)|

## gcn-C

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gcn-C-s1011.json)|137|73|49|1.93949 / 1.95850|0.75110 / 1.45616|[75.1457](records/reload/response-gcn-C-s1011.json)|[55.0600](records/reload/response-gcn-C-s1011.json)|[52.5400](records/holdout/response-gcn-C-s1011.json)|
|[1012](records/training/response-gcn-C-s1012.json)|131|77|37|1.94325 / 1.90950|0.79087 / 1.39501|[74.3857](records/reload/response-gcn-C-s1012.json)|[55.5200](records/reload/response-gcn-C-s1012.json)|[53.2800](records/holdout/response-gcn-C-s1012.json)|
|[1013](records/training/response-gcn-C-s1013.json)|139|74|45|1.94953 / 1.93311|0.73364 / 1.47828|[76.6943](records/reload/response-gcn-C-s1013.json)|[54.0400](records/reload/response-gcn-C-s1013.json)|[52.9800](records/holdout/response-gcn-C-s1013.json)|
|[1014](records/training/response-gcn-C-s1014.json)|145|70|58|1.93657 / 2.00909|0.76476 / 1.44563|[73.9114](records/reload/response-gcn-C-s1014.json)|[54.9600](records/reload/response-gcn-C-s1014.json)|[53.3800](records/holdout/response-gcn-C-s1014.json)|
|[1015](records/training/response-gcn-C-s1015.json)|141|67|49|1.93907 / 1.94935|0.82164 / 1.38811|[72.1229](records/reload/response-gcn-C-s1015.json)|[55.3800](records/reload/response-gcn-C-s1015.json)|[52.9400](records/holdout/response-gcn-C-s1015.json)|
|[1016](records/training/response-gcn-C-s1016.json)|142|100|55|1.95289 / 2.12662|0.63914 / 1.55834|[80.3943](records/reload/response-gcn-C-s1016.json)|[55.4000](records/reload/response-gcn-C-s1016.json)|[52.4200](records/holdout/response-gcn-C-s1016.json)|
|[1017](records/training/response-gcn-C-s1017.json)|126|102|32|1.94987 / 1.95111|0.78215 / 1.39502|[74.4171](records/reload/response-gcn-C-s1017.json)|[55.0600](records/reload/response-gcn-C-s1017.json)|[53.9200](records/holdout/response-gcn-C-s1017.json)|
|[1018](records/training/response-gcn-C-s1018.json)|137|64|49|1.94579 / 1.85182|0.83590 / 1.38041|[72.3257](records/reload/response-gcn-C-s1018.json)|[54.8600](records/reload/response-gcn-C-s1018.json)|[52.6800](records/holdout/response-gcn-C-s1018.json)|

## gcn-I

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gcn-I-s1011.json)|176|163|64|2.07178 / 1.97913|0.98831 / 1.23925|[65.4543](records/reload/response-gcn-I-s1011.json)|[57.1200](records/reload/response-gcn-I-s1011.json)|[54.4600](records/holdout/response-gcn-I-s1011.json)|
|[1012](records/training/response-gcn-I-s1012.json)|181|177|52|2.07970 / 1.98068|0.96695 / 1.23313|[66.2057](records/reload/response-gcn-I-s1012.json)|[57.8600](records/reload/response-gcn-I-s1012.json)|[55.1400](records/holdout/response-gcn-I-s1012.json)|
|[1013](records/training/response-gcn-I-s1013.json)|186|169|66|2.08230 / 2.00352|0.95697 / 1.24814|[66.8371](records/reload/response-gcn-I-s1013.json)|[57.6600](records/reload/response-gcn-I-s1013.json)|[55.7600](records/holdout/response-gcn-I-s1013.json)|
|[1014](records/training/response-gcn-I-s1014.json)|168|159|54|2.07811 / 2.02911|1.02723 / 1.23836|[63.9629](records/reload/response-gcn-I-s1014.json)|[56.9600](records/reload/response-gcn-I-s1014.json)|[54.9800](records/holdout/response-gcn-I-s1014.json)|
|[1015](records/training/response-gcn-I-s1015.json)|185|163|39|2.08207 / 2.03760|1.01582 / 1.24484|[64.3543](records/reload/response-gcn-I-s1015.json)|[56.4800](records/reload/response-gcn-I-s1015.json)|[54.7000](records/holdout/response-gcn-I-s1015.json)|
|[1016](records/training/response-gcn-I-s1016.json)|168|122|31|2.07781 / 1.97525|1.07755 / 1.23473|[61.7171](records/reload/response-gcn-I-s1016.json)|[56.3400](records/reload/response-gcn-I-s1016.json)|[54.1800](records/holdout/response-gcn-I-s1016.json)|
|[1017](records/training/response-gcn-I-s1017.json)|200|148|77|2.08878 / 2.01211|0.98780 / 1.25274|[65.3229](records/reload/response-gcn-I-s1017.json)|[56.2600](records/reload/response-gcn-I-s1017.json)|[54.7000](records/holdout/response-gcn-I-s1017.json)|
|[1018](records/training/response-gcn-I-s1018.json)|168|135|39|2.07787 / 2.03397|1.04741 / 1.24411|[63.0200](records/reload/response-gcn-I-s1018.json)|[56.5200](records/reload/response-gcn-I-s1018.json)|[54.2600](records/holdout/response-gcn-I-s1018.json)|

## gin-I

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gin-I-s1011.json)|143|137|30|5.95924 / 1.99782|0.78781 / 1.17154|[73.1114](records/reload/response-gin-I-s1011.json)|[61.2600](records/reload/response-gin-I-s1011.json)|[59.2600](records/holdout/response-gin-I-s1011.json)|
|[1012](records/training/response-gin-I-s1012.json)|126|96|33|5.84077 / 2.02859|0.73173 / 1.15510|[75.3429](records/reload/response-gin-I-s1012.json)|[62.1800](records/reload/response-gin-I-s1012.json)|[60.0600](records/holdout/response-gin-I-s1012.json)|
|[1013](records/training/response-gin-I-s1013.json)|129|128|28|6.47140 / 1.96461|0.78051 / 1.13396|[73.3943](records/reload/response-gin-I-s1013.json)|[62.1400](records/reload/response-gin-I-s1013.json)|[59.7800](records/holdout/response-gin-I-s1013.json)|
|[1014](records/training/response-gin-I-s1014.json)|157|116|42|6.64273 / 2.02356|0.71606 / 1.15874|[75.8886](records/reload/response-gin-I-s1014.json)|[62.9600](records/reload/response-gin-I-s1014.json)|[61.3000](records/holdout/response-gin-I-s1014.json)|
|[1015](records/training/response-gin-I-s1015.json)|163|154|52|8.02266 / 1.99495|0.70093 / 1.15849|[76.1143](records/reload/response-gin-I-s1015.json)|[62.0000](records/reload/response-gin-I-s1015.json)|[60.7200](records/holdout/response-gin-I-s1015.json)|
|[1016](records/training/response-gin-I-s1016.json)|140|114|29|7.42131 / 2.13471|0.71993 / 1.16954|[75.9086](records/reload/response-gin-I-s1016.json)|[62.3000](records/reload/response-gin-I-s1016.json)|[59.9400](records/holdout/response-gin-I-s1016.json)|
|[1017](records/training/response-gin-I-s1017.json)|146|130|42|6.82890 / 1.95957|0.71226 / 1.16220|[75.6857](records/reload/response-gin-I-s1017.json)|[62.2200](records/reload/response-gin-I-s1017.json)|[60.6200](records/holdout/response-gin-I-s1017.json)|
|[1018](records/training/response-gin-I-s1018.json)|148|93|28|7.65279 / 1.99464|0.78021 / 1.16732|[73.9229](records/reload/response-gin-I-s1018.json)|[61.7200](records/reload/response-gin-I-s1018.json)|[59.8200](records/holdout/response-gin-I-s1018.json)|

## gcn-R

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gcn-R-s1011.json)|216|157|66|2.15616 / 2.10313|1.05044 / 1.25482|[65.3371](records/reload/response-gcn-R-s1011.json)|[56.8200](records/reload/response-gcn-R-s1011.json)|[54.6400](records/holdout/response-gcn-R-s1011.json)|
|[1012](records/training/response-gcn-R-s1012.json)|205|163|74|2.13324 / 2.06290|0.99580 / 1.23734|[66.7171](records/reload/response-gcn-R-s1012.json)|[57.1400](records/reload/response-gcn-R-s1012.json)|[54.7600](records/holdout/response-gcn-R-s1012.json)|
|[1013](records/training/response-gcn-R-s1013.json)|247|214|55|2.13906 / 2.08330|1.01857 / 1.24832|[66.4429](records/reload/response-gcn-R-s1013.json)|[56.8000](records/reload/response-gcn-R-s1013.json)|[55.6200](records/holdout/response-gcn-R-s1013.json)|
|[1014](records/training/response-gcn-R-s1014.json)|187|185|59|2.13462 / 2.08004|1.05671 / 1.25470|[64.6086](records/reload/response-gcn-R-s1014.json)|[56.6400](records/reload/response-gcn-R-s1014.json)|[54.8400](records/holdout/response-gcn-R-s1014.json)|
|[1015](records/training/response-gcn-R-s1015.json)|221|191|45|2.16312 / 2.08335|1.03803 / 1.26120|[65.6971](records/reload/response-gcn-R-s1015.json)|[56.0400](records/reload/response-gcn-R-s1015.json)|[54.1600](records/holdout/response-gcn-R-s1015.json)|
|[1016](records/training/response-gcn-R-s1016.json)|218|186|94|2.14663 / 2.08549|0.97177 / 1.22556|[68.1257](records/reload/response-gcn-R-s1016.json)|[57.3800](records/reload/response-gcn-R-s1016.json)|[55.5400](records/holdout/response-gcn-R-s1016.json)|
|[1017](records/training/response-gcn-R-s1017.json)|216|194|50|2.18683 / 2.20041|1.04118 / 1.26758|[65.4943](records/reload/response-gcn-R-s1017.json)|[55.4800](records/reload/response-gcn-R-s1017.json)|[54.2200](records/holdout/response-gcn-R-s1017.json)|
|[1018](records/training/response-gcn-R-s1018.json)|203|150|44|2.14060 / 2.08013|1.11809 / 1.27546|[62.4743](records/reload/response-gcn-R-s1018.json)|[55.5600](records/reload/response-gcn-R-s1018.json)|[53.9600](records/holdout/response-gcn-R-s1018.json)|

## gin-R

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gin-R-s1011.json)|195|194|67|5.36149 / 3.37113|0.80299 / 1.15292|[72.8514](records/reload/response-gin-R-s1011.json)|[61.0200](records/reload/response-gin-R-s1011.json)|[60.0000](records/holdout/response-gin-R-s1011.json)|
|[1012](records/training/response-gin-R-s1012.json)|208|193|78|4.73851 / 6.31841|0.85874 / 1.15613|[70.6657](records/reload/response-gin-R-s1012.json)|[60.7000](records/reload/response-gin-R-s1012.json)|[58.7600](records/holdout/response-gin-R-s1012.json)|
|[1013](records/training/response-gin-R-s1013.json)|216|138|30|5.74708 / 2.77579|1.00977 / 1.20462|[65.1429](records/reload/response-gin-R-s1013.json)|[58.4400](records/reload/response-gin-R-s1013.json)|[55.9600](records/holdout/response-gin-R-s1013.json)|
|[1014](records/training/response-gin-R-s1014.json)|246|210|25|4.03932 / 2.97102|0.93124 / 1.20234|[68.3429](records/reload/response-gin-R-s1014.json)|[58.5800](records/reload/response-gin-R-s1014.json)|[56.1400](records/holdout/response-gin-R-s1014.json)|
|[1015](records/training/response-gin-R-s1015.json)|174|160|31|4.14368 / 3.96487|1.07034 / 1.26690|[62.7286](records/reload/response-gin-R-s1015.json)|[55.9200](records/reload/response-gin-R-s1015.json)|[54.7800](records/holdout/response-gin-R-s1015.json)|
|[1016](records/training/response-gin-R-s1016.json)|180|160|33|4.80287 / 2.45565|1.06305 / 1.23870|[63.6029](records/reload/response-gin-R-s1016.json)|[56.7000](records/reload/response-gin-R-s1016.json)|[54.7000](records/holdout/response-gin-R-s1016.json)|
|[1017](records/training/response-gin-R-s1017.json)|208|164|96|4.39115 / 3.05259|0.78757 / 1.14825|[73.3229](records/reload/response-gin-R-s1017.json)|[61.5000](records/reload/response-gin-R-s1017.json)|[59.6400](records/holdout/response-gin-R-s1017.json)|
|[1018](records/training/response-gin-R-s1018.json)|239|180|48|4.65929 / 3.61265|0.99781 / 1.20352|[65.8714](records/reload/response-gin-R-s1018.json)|[57.9000](records/reload/response-gin-R-s1018.json)|[56.1600](records/holdout/response-gin-R-s1018.json)|

## gcn-G

|编号|轮数|选轮|降率|首轮损失（训 / 验）|入选轮损失（训 / 验）|F|V|U|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|[1011](records/training/response-gcn-G-s1011.json)|131|117|28|2.01735 / 1.96029|0.98647 / 1.26857|[65.5971](records/reload/response-gcn-G-s1011.json)|[56.8000](records/reload/response-gcn-G-s1011.json)|[55.2200](records/holdout/response-gcn-G-s1011.json)|
|[1012](records/training/response-gcn-G-s1012.json)|156|154|57|2.03436 / 1.95308|0.80806 / 1.30060|[72.8286](records/reload/response-gcn-G-s1012.json)|[57.8600](records/reload/response-gcn-G-s1012.json)|[55.4800](records/holdout/response-gcn-G-s1012.json)|
|[1013](records/training/response-gcn-G-s1013.json)|134|134|32|2.03663 / 1.93543|0.94344 / 1.25373|[67.4714](records/reload/response-gcn-G-s1013.json)|[57.5200](records/reload/response-gcn-G-s1013.json)|[54.6800](records/holdout/response-gcn-G-s1013.json)|
|[1014](records/training/response-gcn-G-s1014.json)|156|139|41|2.02278 / 2.06711|0.85764 / 1.27259|[71.2286](records/reload/response-gcn-G-s1014.json)|[57.7200](records/reload/response-gcn-G-s1014.json)|[55.3600](records/holdout/response-gcn-G-s1014.json)|
|[1015](records/training/response-gcn-G-s1015.json)|164|157|74|2.02247 / 1.94795|0.75231 / 1.32858|[75.0886](records/reload/response-gcn-G-s1015.json)|[57.6600](records/reload/response-gcn-G-s1015.json)|[55.3400](records/holdout/response-gcn-G-s1015.json)|
|[1016](records/training/response-gcn-G-s1016.json)|155|104|60|2.04552 / 1.95073|0.83690 / 1.28155|[71.6857](records/reload/response-gcn-G-s1016.json)|[57.3600](records/reload/response-gcn-G-s1016.json)|[56.1600](records/holdout/response-gcn-G-s1016.json)|
|[1017](records/training/response-gcn-G-s1017.json)|143|111|25|2.04190 / 1.96740|0.96535 / 1.24091|[66.5686](records/reload/response-gcn-G-s1017.json)|[57.3600](records/reload/response-gcn-G-s1017.json)|[55.0800](records/holdout/response-gcn-G-s1017.json)|
|[1018](records/training/response-gcn-G-s1018.json)|136|112|42|2.04123 / 1.94228|0.93382 / 1.24444|[67.6886](records/reload/response-gcn-G-s1018.json)|[57.8000](records/reload/response-gcn-G-s1018.json)|[55.1800](records/holdout/response-gcn-G-s1018.json)|
