# V3.8 复算与恢复

## 只用公开仓库

从 coder-v3.8 的干净副本开始，使用 Python 3.12 和 NumPy。校验约需 1 GiB 临时空间，建议留 2 GiB。无需导入权重或执行预测代码。

~~~bash
R=$(git rev-parse --show-toplevel)
V="$R/research/V3.8"
cd "$V"
sha256sum --quiet -c SHA256SUMS
python3 -B check38.py
python3 -B check_gpu38.py
~~~

check_gpu38.py 解包到独立临时目录，校验协议、清单、批次、确认封存、开发分档和请求顺序，依据每条已判分记录复算各表。仅最初的隔离判分需要运行生成代码。正式目录为 [gpu](gpu)，同名根目录 CSV 是前期 CPU 结果。每个 scored 文件包含原词元、代码、EOS、用例计数和判定。失败见证在 [cases.jsonl](gpu/cases.jsonl)，核对实际值时只使用原隔离器做两项单例等值测试。CPU 试跑细节参见[历史复现文档](CPU_REPRODUCE.md)，其中当时尚未完成 GPU 实验的说明已由本报告更新。

## 持有私有资产时恢复

在含 data、sets、jobs、outputs 的私有运行目录执行。下列命令对两个 CR 终点各核对一次端点与联合断点摘要、优化器步数、进度、随机状态、64 条原始生成。只使用信任的本次断点，先检查哈希。程序写入 restored-*.json，复查时使用独立运行目录挂接前述四个子目录。需要完整的 V3.6/src 和 V3.7/common.py 等依赖。

~~~bash
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python3 -B "$V/restore_gpu38.py" 8000000-D1-3811-CR cuda
python3 -B "$V/restore_gpu38.py" 40000000-D1-3811-CR cuda
~~~

对未完成作业，核查上一次中断原因并保证 GPU 空闲，在原始受控运行目录用相同封存版本的 gate38.py run 恢复。保留原日志，启动时读取 resume.pt 内优化器、缩放、下一次 g、位置、步数与随机状态。数据发生器由种子和步数重建。已有 summary 的作业跳过。不要改变正式训练长度或复用已揭晓确认来筛选。

## 独立重训

训练环境为 V100 SXM2 16 GiB，Python 3.14，Torch 2.12.1+cu126，FP32。训练机缺 NumPy 的初始化警告保留在私有日志中，训练路径不依赖 NumPy。评测和统计在桌面使用 Python 3.12.3、bwrap、NumPy 和 CPU Torch。下文以相同的逻辑工作目录表示两端。同一台机器不能兼任时，在桌面做数据生成和判分，将相应的 sets、verified38.json、scored 目录同步到训练端。反向只取测量日志和预测，不传权重。隔离步骤用系统 Python 和归档最小只读根，禁止直接运行生成程序。命名空间自检失败应保留预测，等待隔离恢复。

在仓库根目录提取冻结提交的源码。W、F 需预先指定为仓库外新的空目录的绝对路径。DATA_M、SETS37 分别指向按原许可核验的 M 目录、V3.7 划分。历史依赖应保留原布局。冻结程序会列举同目录所有 py 文件，因此重训和报告分别使用 S 和 V。

~~~bash
cd "$R"
mkdir -p "$F" "$W"
git archive c6ebfeb research/V3.6/src research/V3.6/protocol.json research/V3.7 research/V3.5/received/M/novel34.jsonl research/V3.8 | tar -xf - -C "$F"
S="$F/research/V3.8"
cd "$W"
ln -s "$DATA_M" data
ln -s "$SETS37" sets37
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python3 -B "$S/data38.py"
cmp splits38.json "$S/splits38.json"
python3 -ISB "$S/judge38.py" verify
cmp verified38.json "$S/verified38.json"
python3 -B "$S/audit38.py"
~~~

先运行 GPU 验收。早期试跑在 9a0ca2f 上启动，正式提交加了图路径。未设 LB38_GRAPH 时使用普通训练。图测试子目录需要能找到 data 和 sets。

~~~bash
unset LB38_GRAPH
arms=(CR C2 C0 CJ T L G)
python3 -B "$S/gate38.py" hardware
python3 -B "$S/validate38.py" cuda
python3 -B "$S/controls38.py" cuda
python3 -B "$S/check_product38.py" cuda
python3 -B "$S/pilot38.py" cuda 800 16 gpu-pilot "${arms[@]}"
python3 -ISB "$S/judge38.py" score gpu-pilot pilot
python3 -B "$S/gate38.py" calibrate "${arms[@]}"
replay38_pair() {
  python3 -B "$S/train38.py" cuda CR 3800 D1 64000 replay 7
  python3 -B "$S/train38.py" cuda CR 3800 D1 64000 replay
  python3 -B "$S/train38.py" cuda CR 3800 D1 64000 direct
  python3 -B "$S/replay38.py" replay direct
}
replay38_pair
mkdir graph-test
cd graph-test
ln -s ../data data
ln -s ../sets sets
export LB38_GRAPH=1
python3 -B "$S/graph38.py" "${arms[@]}"
python3 -B "$S/graph_prep38.py" "${arms[@]}"
replay38_pair
cd ..
~~~

确认验收全部通过后冻结并执行。以下顺序与本次逻辑分档一致，命令串行以方便复验。原运行在 8M 诊断期间已生成完整延长名单并在 8M 测速后切换，诊断、测速按已完成文件跳过。

~~~bash
python3 -B "$S/gate38.py" freeze ABC 8000000
python3 -Bu "$S/gate38.py" run
python3 -B "$S/stage38.py" decision
python3 -ISB "$S/grade_stage38.py" outputs
python3 -B "$S/extend38.py" record
python3 -B "$S/stage38.py" diagnose
python3 -B "$S/stage38.py" bench
~~~

仅在 decision.json 的 eligible 为真且资源足够时执行整个延长组。本次触发该组。

~~~bash
python3 -B "$S/extend38.py" extend
python3 -Bu "$S/gate38.py" run
python3 -B "$S/stage38.py" diagnose
python3 -B "$S/stage38.py" bench
~~~

只在预定名单全部落盘且开发阶段已结束时生成确认。seal 会复查全部批次、有效目标和代码，confirm 再次核对并按文件原子保存。后续版本应使用新的未揭晓划分。

~~~bash
python3 -B "$S/eval38.py" seal
python3 -B "$S/eval38.py" confirm
python3 -ISB "$S/grade_stage38.py" outputs probes
python3 -ISB "$S/throughput38.py" perf8000000
python3 -ISB "$S/throughput38.py" perf40000000
python3 -B "$S/analyze38.py" pilot pilotstats.csv gpu-pilot
mkdir report
python3 -ISB "$V/cases38.py" report/cases.jsonl
python3 -B "$V/bundle38.py" bundle . report
python3 -B "$V/bundle38.py" tables . report
~~~

bundle 接收显式白名单中的数值文件、批索引及生成物。原始计时、环境、内核版本和压缩库差异可能带来不同字节或速度，不应强行要求独立重训等于原运行。重新统计既有归档使用最上方 check_gpu38.py。重训不需要密码文件、SSH 配置或网络服务。
