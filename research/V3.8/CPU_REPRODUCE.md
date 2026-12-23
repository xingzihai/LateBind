# V3.8 复算、恢复与后续 V100 执行

从 coder-v3.8 的干净目录开始。训练工作目录 W 必须独立于源码，所有大对象只在 W 创建。文章中的终点均为非正式 CPU 工程试跑，正式命令尚未在 V100 验证。当前下载不含权重、数据和认证信息。

## 仓库内复算

CPU 使用 Python 3.12、PyTorch 2.14.1+cpu、NumPy。check38.py 只读取数字记录。生成的程序只能通过归档隔离器运行。

~~~bash
R=$(git rev-parse --show-toplevel)
V="$R/research/V3.8"
cd "$V"
sha256sum --quiet -c SHA256SUMS
python3 -B check38.py
OPENBLAS_NUM_THREADS=1 python3 -B check_core38.py
~~~

为全新复验在仓库之外或独立工作区内建立空 W。已按 V3.7 许可和复现说明取得 M 的目录含 manifest.json、vocab.json、parent.jsonl、more.jsonl。另需 V3.7 的三个 sets 文件，可在另一空目录用 scope.py 重建。下列命令均以 W 为当前目录，V 仍指本目录。

~~~bash
mkdir -p "$W"
cd "$W"
ln -s "$DATA_M" data
ln -s "$SETS37" sets37
export OMP_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1
python3 -B "$V/data38.py"
cmp splits38.json "$V/splits38.json"
python3 -ISB "$V/judge38.py" verify
cmp verified38.json "$V/verified38.json"
python3 -B "$V/audit38.py"
python3 -B "$V/validate38.py" cpu
python3 -B "$V/controls38.py" cpu
python3 -B "$V/train38.py" cpu CR 3800 D1 16000 replay 2
python3 -B "$V/train38.py" cpu CR 3800 D1 16000 replay
python3 -B "$V/train38.py" cpu CR 3800 D1 16000 direct
python3 -B "$V/replay38.py" replay direct
~~~

隔离要求与 V3.7 相同，系统 Python 3.12、bwrap、只读最小根与独立网络命名空间。命名空间自检失败时停止判分。不要直接执行预测。参考核及训练代码仅需 PyTorch。GNU sha256sum 校验检查清单本身以外的文件。

## CPU 工程复验

~~~bash
OMP_NUM_THREADS=4 python3 -Bu "$V/pilot38.py" cpu 128 8 micro CR C2 C0 CJ T L G
OMP_NUM_THREADS=6 python3 -Bu "$V/pilot38.py" cpu 800 16 pilot2 CR
python3 -ISB "$V/judge38.py" score micro pilot
python3 -ISB "$V/judge38.py" score pilot2 pilot
python3 -B "$V/analyze38.py" pilot micro.csv micro
OMP_NUM_THREADS=2 python3 -B "$V/probe38.py" micro/CR cpu probe-micro-CR narrow dev
python3 -ISB "$V/judge38.py" score probe-micro-CR probe
python3 -ISB "$V/witness38.py" probe-micro-CR narrow witness-micro.jsonl
python3 -B "$V/analyze38.py" probe . probe-micro-CR
~~~

其他 Core 的训练窄集使用 2 线程，开发集用 3 线程，目录分别为 probe-micro-臂、probe-dev-臂。长试跑使用 probe-pilot。T/L/G 可调用 eval38.predict 生成 dev，目录 dev-臂。bench38.py 加 --quick 仅测两轮固定 B1/32 和 128 请求，供 CPU 通路检查。正式测速不加此开关。

持有本轮私有目录时，可在空 W 仅挂接 M 和已校验的 sets，下面第二参数指向原始包含 CR/end.pt 的目录。程序先校验权重摘要，再在新进程复现 64 个输出并逐 token 核对。不同 PyTorch 构建可能出现舍入差异。pilot1 是中断日志，没有终点。pilot2 的 resume.pt 用于同参数未完成作业，切勿续训已完成终点。

~~~bash
OMP_NUM_THREADS=6 python3 -B "$V/restore38.py" pilot2 "$PRIVATE_PILOT2"
~~~

## V100 待执行部分

在服务器独立 W 复用原有 PyTorch 环境与许可数据。先检查设备、时间、空间和隔离条件。若服务器缺少隔离器，保留原始输出，在已通过自检的桌面判分后把 scored 与 verified38.json 按原目录带回。只需同步源码及小型结果，不向仓库上传私有路径、权重和 M。以下提供分步入口，任何一步异常先查清原因，保留失败目录。

~~~bash
python3 -B "$V/gate38.py" hardware
python3 -B "$V/validate38.py" cuda
python3 -B "$V/controls38.py" cuda
python3 -B "$V/train38.py" cuda CR 3800 D1 64000 gpu-replay 7
python3 -B "$V/train38.py" cuda CR 3800 D1 64000 gpu-replay
python3 -B "$V/train38.py" cuda CR 3800 D1 64000 gpu-direct
python3 -B "$V/replay38.py" gpu-replay gpu-direct
python3 -Bu "$V/pilot38.py" cuda 800 16 gpu-pilot CR C2 C0 T L CJ G
python3 -ISB "$V/judge38.py" score gpu-pilot pilot
python3 -Bu "$V/gate38.py" calibrate CR C2 C0 T L CJ G
~~~

依据校准估时，按完整档位选择 A、AB、ABC，G 工程未就绪时可选 AJ、AJC。冻结前检查各臂梯度、EOS、实际通过和校准时间。清单要求入选臂长试跑在训练窄集全部过拟合。示例为 ABC，不代表已经获验收。STOP 文件在更新后触发保存和返回。长作业应在服务器本地受监控执行，检查温度、ECC 和磁盘，不依赖桌面长连接。若断线，先查日志和锁，再按原命令恢复。重放保留所有日志段，断点后的重复步骤按 step 仅计一次。

~~~bash
python3 -B "$V/gate38.py" freeze ABC 8000000
python3 -Bu "$V/gate38.py" run
python3 -Bu "$V/eval38.py" dev
~~~

对每个 jobs/JOB 子目录，先给 outputs/JOB 判分，并在 Core 上跑 probe38.py。若考虑 D，在任何确认生成前按协议检查开发条件、整组可行性、另存 A 清单并锁定新的完整清单。当前 gate38.py 自动调度范围到 C，不自动决策或追加 D。以下操作会消耗确认集，只有正式任务到达锁定阶段才可执行。不可用 CPU 小试跑解封。

~~~bash
python3 -B "$V/eval38.py" seal
python3 -Bu "$V/eval38.py" confirm
for dir in outputs/*; do python3 -ISB "$V/judge38.py" score "$dir" full; done
python3 -B "$V/analyze38.py" confirm . outputs
mkdir perf
for arm in CR C0 C2 T L CJ G; do
  python3 -Bu "$V/bench38.py" "jobs/8000000-D1-3811-$arm" cuda "perf/bench-$arm.json"
done
python3 -ISB "$V/throughput38.py" perf
~~~

仅测验收通过并入选的臂。性能表需同时核对原始请求、输出长度和正确分子。正式结果应另附主比较、逐题失败及恢复证据，不能复用 CPU 表的分母。

## 追加改名与 CPU 复测

~~~bash
cd "$W"
OMP_NUM_THREADS=4 python3 -B "$V/edit38.py" pilot2/CR cpu-edits
python3 -ISB "$V/judge38.py" score cpu-edits probe
mkdir repeat
OMP_NUM_THREADS=2 python3 -B "$V/cpu_repeat38.py"
~~~

公开的 evidence/edits 为上述 scored 内容。edit_summary38.py 在 V 下读取归档分数后重算 edits.csv。repeat.csv 为独立 CPU 复测，cpu_speed.csv 保留先前有并发负载的快速检查。运行目录中同名文件不要覆盖。
