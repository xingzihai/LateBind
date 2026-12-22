# V3.6 交接与恢复

先读 [研究报告](REPORT.md)、[原始交接](handoff/README.md) 与 [冻结协议](protocol.json)。所有题面均为已知诊断。历史对照见 [V3.5](../V3.5/HANDOFF.md)。本目录以 2026-12-22 北京时间记录，队列时间戳为 Unix 秒。

## 无权重复核

在本目录运行 sha256sum -c SHA256SUMS。分析脚本预期从独立工作目录运行，其中 repo 指向本分支根目录，src、scores、runs、ce、perf 和根级脚本、CSV、JSON、JSONL 由本目录复制。保留原 repo，只在工作副本写输出。Python 3.12、NumPy、Matplotlib 下运行以下命令。

~~~bash
python3 -B stats36.py
python3 -B decline.py
MPLCONFIGDIR=/tmp/lb36-mpl python3 -B plot36.py
python3 -B tables36.py
~~~

表格源路径相对工作目录。scores/A2711 等为旧臂重评，probe 为变量对照。SF11 表示 S 阶段 F 数据种子 2711，PM13 表示 P 阶段 M 数据种子 2713。旧端点在 repo/research/V3.5/received 下，BA11 等引用旧 B 组。evaluation 复核臂重复出现，按数据、种子、阶段 token 与模型去重。paired 的 left、right 仅计独胜，intervals 左减右。scores 含生成 token、代码、EOS、判分，映射测试用例见旧版 received 及 LateBind-V35-Overnight/diagnostics/judge.jsonl。perf 每行含一轮，answers 中 index 对 128 取模对应 novel34 原顺序，checks 按六轮展开对齐。校验通过后才可在支持无网络 Bubblewrap 的主机执行 python3 -ISB perfgrade.py，禁止在宿主直接运行生成代码。旧结果重生成用 legacy.py 与 grade36.py，前者需要相邻 night35/received 权重目录；cross36.py 需要相邻 runs/v34-100m 的 2705 long 目录。定时队列、评分器及 CE 脚本包含历史截止时间，重跑须在新副本更新，不要沿用旧输出目录。

## 模型恢复

[下载](DOWNLOADS.md) 后逐包校验 assets_manifest.json 中 bytes、sha256 与各成员哈希。在独立工作目录展开，结构为 runs/SF11/seed-2711 等，保留仓库内同路径 settings、summary 和 steps。每包五个单臂 pt、五个全臂阶段 pt、一个含优化器的 pair.pt。后者是完整终点；中途阶段只供推理，无优化器。src 是实际执行副本，仓库根级旧源码不能直接加载 pre 模型，尤其读写时序由工厂参数决定。示例在工作目录运行。

~~~python
from pathlib import Path
import sys
sys.path.insert(0, "src/LateBind-Coder-V3")
from evaluate34 import load, codec, rows, run
d=Path("repo/research/V3.5/received/F")
net=load(Path("runs/PF11/seed-2711"),"pre17","cpu")
print(run({"pre17":net},codec(d/"data"),rows(d/"novel34.jsonl")[:1]))
~~~

训练数据按 V3.5 复现说明在 A、F、M 下重建 data，核对 protocol.json 的 manifest 及内部哈希。未再分发受限语料。各组放置同名六套题面，queue36.py 的旧版控制训练和 post36.py 复核要求相邻 night35 的旧训练器、各组原权重与逐步日志。单作业示例在空输出目录运行，CUDA 环境见报告。

~~~bash
python3 -Bu src/LateBind-Coder-V3/test36.py cuda
python3 -Bu src/LateBind-Coder-V3/train36.py --pilot --precision amp --data F/data --out fresh/seed-2711 --tokens 100000000 --interval 20000000 --seed 2711 --extra pre9 pre17 base
~~~

S 阶段改用 --extra S Taux base。中断时仅对同配置未完成作业追加 --resume。短跑恢复见 queue36.py 的 checkgate。正式步日志记录每步累计输入、答案、批哈希、目标、lr、用时。复现性能用 benchqueue.py 或单次 python3 -Bu perf36.py pre17 2711，按脚本布局在工作根下放置 PF11、SF11、perf 及旧版控制样本，使用空结果目录。传输脚本 collect36.py 仅供审阅，依赖操作者自行提供的连接和 LB_HOST；发布凭据、本机连接和上传程序均不随档案分发。
