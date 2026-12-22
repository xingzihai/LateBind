# V3.7 复现指南

从 `coder-v3.7` 的干净克隆开始。本文中 R 是仓库根目录，V 指向本目录，W 是独立的新运行目录。不要在旧运行目录复用输出路径。模型类和评测器依赖同级 V3.6 归档及 V3.5 题库，不能只取根级旧模型。Python 3.12 和 NumPy 可汇总，图用 Matplotlib 与 Noto Sans CJK。训练主机沿用 PyTorch 2.12.1+cu126、V100 SXM2 16 GB。CPU 诊断主机用 PyTorch 2.14.1+cpu。FP32 贪心结果依赖硬件、批形状和库版本。

~~~bash
R=$(git rev-parse --show-toplevel)
V="$R/research/V3.7"
W=$(mktemp -d)
cd "$V"
sha256sum --quiet -c SHA256SUMS
python3 -B validate37.py
(cd ../V3.6 && python3 -B ../V3.7/scope_check.py)
~~~

## 复算既有记录

在独立克隆内重算以下派生表，不会执行预测程序。无须获取训练语料。intervals.csv 的两项主比较为 confirm_both 下的 TV−TD、LV−LD。四式全过用同一母题的四种措辞同时通过。时间表中 middle 复用长队列的子集，不要与 all 叠加计数。

~~~bash
cd "$V"
python3 -B tail37.py
python3 -B analyze37.py full
python3 -B aggregate.py
python3 -B controls.py
python3 -B secondary_stats.py
MPLCONFIGDIR="$W/mpl" python3 -B plot37.py
~~~

`scores` 按 阶段-种子-臂-[可选快照]-套件 命名。M/F 前缀是旧模型开发诊断，P1 是新 M，O、mix 是 P2。F1 在 supplement/scores。novel34 的题号和 split 联合索引旧题。作用域记录的 id 对应生成器行。failure 为从 0 起的首个失败用例或非运行错误类别。候选 ll 顺序为正确、反向，margin 为首分歧正确减反向，top 是整个词表首选。class_correct 在无版本损失臂只表示共享嵌入探针。training.csv 中 unique 和 repeated 仅计新题，逐步日志保留新题抽样序号。批哈希含输入、目标和原八字段，打乱映射由 stream37.py 按固定种子重建，哈希在 settings.json。

## 恢复权重

从 [Release](https://github.com/xingzihai/LateBind/releases/tag/coder-v3.7-research) 只下载需要的包。restore37.py 不解包到当前目录，核对 ZIP、成员、终点、优化器和 CPU 生成。可换任意已发布作业和其中的臂。

~~~bash
cd "$V"
gh release download coder-v3.7-research --repo xingzihai/LateBind --pattern V37-O-3711.zip --dir "$W"
python3 -B restore37.py "$W/V37-O-3711.zip" TO
~~~

若需恢复整个作业，将校验后的 ZIP 在空目录中展开到 W/runs/O-3711，将本目录 runs/O-3711 中的 settings、summary、steps 同放该处。F1 对应 supplement/P1-种子。pair.pt 为含优化器的联合终点，snapshot 只有模型；正式终点已达到预算，不应追加训练。重新运行未完成队列要求保留同配置 pair.pt 和原代码，训练器核对设置和哈希。无断点的失败目录应另行保留，在新路径开始。

## 重建数据与隔离判分

按 [V3.5 交接](../V3.5/HANDOFF.md) 在许可范围内重建 M 和 F 数据。DATA_M、DATA_F 各含 manifest.json、vocab.json、parent.jsonl、more.jsonl，文件内部哈希由 corpus 强制核对。本轮没有再发布受限语料。构造器写入 W/sets，另将审计表、样例与分区哈希写入当前目录，需与冻结文件比对。封存后不要查看确认题再调整候选。

~~~bash
cd "$W"
ln -s "$DATA_M" data
python3 -B "$V/scope.py" data sets
cmp splits.json "$V/splits.json"
python3 -ISB "$V/judge.py" verify sets
cp sets/train.jsonl sets/dev.jsonl .
cp "$R/research/V3.5/received/M/novel34.jsonl" .
~~~

隔离主机使用系统 Python 3.12 与 /usr/bin/bwrap。每次运行先校验冻结 harness、网络命名空间和只读根，仅保留 Python、必要库、harness。进程上限 0，地址空间 160 MiB，CPU 6 秒，每例 35 ms，每批外层超时 9 秒。隔离自检失败立即停止，保留 raw，禁止在宿主直接运行生成的程序。分数复核可在全新工作目录以归档 scores 作为输入，禁止用原路径覆盖结果。

~~~bash
cd "$W"
python3 -ISB "$V/judge.py" score "$V/scores" sets checked
python3 -ISB "$V/judge.py" score "$V/supplement/scores" sets checkedF
~~~

## 训练、推理与确认

使用 W 作当前目录，先核对设备空闲、数据和磁盘。GPU 侧只用 PyTorch，无 NumPy 依赖。DEADLINE 为另行授权的新窗口结束 Unix 秒数。queue37.py 每 30 秒检查，STOP 文件或温度、ECC、空间异常将停机。不要沿用历史截止时间。单作业例和全队列为两种入口。

~~~bash
cd "$W"
python3 -Bu "$V/gate.py"
python3 -Bu "$V/train37.py" P1 3711 runs/P1-3711 100000000
python3 -Bu "$V/queue37.py" "$DEADLINE" > queue.jsonl
python3 -Bu "$V/formal.py" dev
~~~

全队列跳过已有 summary 的作业。gate 先做短跑，P1 五臂、O 两臂、mix 六臂。正式队列内所有比较从头配对。dev 步还生成所有 novel34 快照、选点和混合组前 32 个训练母题诊断。若在同一工作机执行评测，请用隔离主机对应的 Python 环境和数据布局，W/data 与 W/sets 相邻。

~~~bash
cd "$W"
python3 -ISB "$V/judge.py" score raw sets scored
~~~

本轮确认已完成，常规复核直接读归档即可。原一次性命令如下，仅适用于同一批锁定权重和脚本。重训得到不同哈希时需另行登记新复验，不要改写原锁。lock37.py 记录了本轮锁生成方式，要求本目录有 186 个确认前评分文件，不能对现有完整档案重跑。

~~~bash
cd "$W"
cp sets/confirm.jsonl .
python3 -Bu "$V/formal.py" confirm
python3 -ISB "$V/judge.py" score raw sets scored
~~~

F 补充需要 W 已有 gate.json 和三份输入，执行以下命令。它只派生 F 哈希与 P1 作业列表，训练模型和批次逻辑不变。为防误读，F 目录仍叫 P1，collect_f.py 归档名称改为 F1。

~~~bash
cd "$W"
python3 -B "$V/supplemental.py"
ln -s "$DATA_F" supplement/data
cd supplement
python3 -Bu research/V3.7/queue37.py "$DEADLINE" >queue.jsonl
python3 -Bu research/V3.7/formal.py dev
cd "$W"
python3 -ISB "$V/judge.py" score supplement/raw sets scoredF
~~~

## 机制与性能

LEGACY36 为包含已恢复 SM11 等作业和配置的目录。LEGACY35_A 为含 A 组 2711–2715 各阶段快照和原套件、分数的目录。性能入口要求 W 的同级 study36 指向 LEGACY36，并保持 Python 导入路径中的 V3.6 为实际归档。若 W 下已有 perf 请另建空目录。profiling 不与训练共享 GPU。以下命令按需选用，最后几项在独立克隆的 V 下再生表格。

~~~bash
cd "$W"
mkdir legacy_raw
python3 -B "$V/predict.py" legacy "$LEGACY36" sets legacy_raw
python3 -ISB "$V/judge.py" score legacy_raw sets legacy_scores
python3 -B "$V/decline37.py" "$LEGACY35_A"
python3 -B "$V/intervene.py" runs sets
python3 -B "$V/transfer.py" sets runs transfer_raw
python3 -ISB "$V/edit_grade.py" sets transfer_raw
python3 -Bu "$V/bench.py"
python3 -ISB "$V/performance37.py"
cd "$V"
python3 -B examples37.py "$W/sets"
python3 -B diagnosis.py "$W/sets"
~~~

collect37.py、collect_f.py 仅为双机传输记录，依赖操作人自己的 LB_HOST 与远端约定目录。单机采用 package37.py 校验及打包，不需要远端连接。打包在当前目录写入 runs 和 assets_manifest.json，请使用空归档目录，避免与训练目录混用。发布凭据及上传脚本不随包分发。
