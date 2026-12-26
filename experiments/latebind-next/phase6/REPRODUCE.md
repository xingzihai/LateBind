# Phase VI 最终复算与恢复

当前状态为 **176 个终点已经完成唯一一次内部确认**。默认只复算。不要删除 reports/freeze.json，不要再次生成确认数据或运行 freeze6.py freeze、confirm。以下命令均从仓库的 experiments/latebind-next 目录执行。所有权重、完整优化器、原始文本和逐题分数仅在私有副本中使用。

## 1　无需权重的公开复算

Python 3.12、NumPy 2.3.5 和 Node.js。以下命令不运行模型。profile6.py 会重建对应的统计表，建议在干净副本执行。核心核验只需要第一条。

```sh
python phase6/post/verify.py
python phase6/test_closure6.py
node phase6/g1dev.mjs
node phase6/coredev6.mjs
node phase6/learning6.mjs
python phase6/profile6.py R50
python phase6/profile6.py R50 R25 R75
python phase6/profile6.py Q2 Q1
```

公开核验器使用 failures.csv 的镜像失败下标还原每模型的 512 位命中向量。索引为 2 × 母簇号 + 镜像号，从 0 起算。独立检查 176 模型、880 结果、1,240 配对、50 个按母簇重采样的区间、20 个四人和同末身份区间以及 240 个留一结果。预期输出 `verified 176 880 1240 50 20 240`。learning6.mjs 默认在内存复算后按字节比较 32 条汇总和 704 条轨迹，--write 只供重建开发分析表。正式面板没有被探索脚本读取。

- reports/closure-*.csv 为该次完整开发统计，原始 G1、G2、分臂轨迹保持各自文件。逻辑时间含共享前缀，物理训练只更新一次共享状态。重建的 G1 计时与旧表有别。
- 主表 main、stable、paired、summary、matched、factors 和 decision 均为一次确认结果。Q1-R0、Q2-R0 只按相同的 G1 6201 八格计算。Q0 是别名。profile-q 表中的 R100 为同子集参考，不是 Q0。
- identity、units、sensitivity 是身份和留一分析，rank-errors 为按今天候选间隔分层的错问。examples 是各方向首个差异组，failures 是全部失败镜像索引，不包含私有模型。空格分隔的索引列可能为空。
- 冻结前的辅助脚本 interruption6.py 对 Q 日志遗漏了第 129 步额外打印。请用 post/verify.py --logs 检查 Q 日志。R50 的重放仍用 interruption6.py R50。辅助核对不参与模型、门槛或评分。

## 2　私存恢复

所有者需使用本次最终索引及它引用的 G2 原索引。使用本次允许访问的私有原件，先按索引核验大小和 SHA-256。实际私存为 G2 的 LB6B-Data、16 个 P 和 32 个基线，加本轮 LB6C 的 185 个独立包。新增包共 18,711,702,887 字节。分批索引是累计快照，不能重复计数。完整恢复建议至少预留 60 GiB。无足够空间可仅做公开复算。

```sh
export PYTHONPATH="$PWD/modern:$PWD/phase2:$PWD/phase3:$PWD/phase4:$PWD/phase5:$PWD/phase6"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LATEBIND_RUN="$PWD/runs/phase6"
export LB6_RUN="$LATEBIND_RUN"
export LB6_CACHE="$LB6_RUN/cache"
mkdir -p "$LB6_CACHE" "$LB6_RUN/private"
python -c 'from train6 import verify_lock;verify_lock()'
```

在新的运行目录操作，PKG 设为私有原件所在目录的绝对路径。只放上述两批选定包。以原文件名调用安装函数，免改包名前缀。装入私有元数据时 Seal 和 Records 含共同副本，顺序固定，防止随运行增长的日志重叠。Records 自带相同的冻结清单及更完整日志，完整恢复时使用 Records 即可。Seal 是确认前的独立保底副本，不需要重复装入。

```sh
export PKG
python - <<'PY'
from archive6 import *
root=Path(os.environ['PKG'])
g2=sorted(root.glob('LB6B-*.zip'))
fresh=sorted(root.glob('LB6C-*.zip'))
assert len(g2)==49 and len(fresh)==185
assert not list(OUT.glob('G*/done.json'))
for f in g2+fresh:
    if f.name!='LB6C-Seal.zip':
        install(f,OUT,CACHE)
from freeze6 import frozen,cached,LOCK
assert digest(OUT/'fixed/freeze.json')==digest(LOCK)
weights=frozen()
assert len(weights)==176
for n,h in weights.items():
    assert fingerprint(loadmodel(n))==h
    assert not cached(n,h)
for f in OUT.glob('G*-P/done.json'):
    n=f.parent.name
    m,history=restore(CACHE/n/'resume.npz',state(factors(n.split('-')[0])[3]))
    assert m['name']==n and len(history)==128 and history==readj(OUT/n/'curve.json')
print('restored')
PY
python phase6/post/verify.py --logs
python -c "from recovery6 import replay; print([replay('G2C1P1I61O1',a) for a in ('R0','R100')])"
```

已实测 G2 全量逐包精简恢复、新归档逐包暂存目录验证、抽包远端回读与跨段重放。未在一个全新大盘目录把全部 234 个远端包同时重装。以上完整恢复流程按实际安装函数整理。代码哈希与冻结不符时停止，使用固定版本，禁止重写冻结文件绕过检查。冻结代码为 521a51b 下 phase6 顶层的 Python 文件。原训练锁仍保持。post 子目录和学习轨迹复算在冻结后另加。

## 3　使用已确认的私有缓存复算

以下命令只在隔离恢复副本内重算。stats6.py 根据已有 FP32 分数核对自由解码、指纹、五面板聚合，并重建 questions.csv.gz。执行前另存私有逐题原件。不可用缺失权重或缺失面板替换已经完成的确认。

```sh
python phase6/stats6.py
python phase6/analysis6.py
python phase6/errors6.py
python phase6/post/verify.py --logs
```

每条私有逐问记录有 model、panel、mother、mirror、swap、person 六个配对索引，以及正文、问题、参考、原预测、起止、错误、间隔、篇内排名与整组成功指示。共 2,162,688 行数据。Confirm_ 包每个 8 个模型，共 22 份，含 880 个面板的原始分数和自由地址。开发在 128、256、384、512 步评测，R 的首个快照在对应 P，Q 自带 w128。w256、w384 为权重快照，末次 resume.npz 含完整可还原的参数、Adam 双矩和历史，未更新嵌入按确定性初值重建。训练期每 64 步滚动断点会被后续完整状态替换。

历史训练流程与 64 步断点说明见 [原复现文档](CORE-REPRODUCE.md) 与 [本轮续跑记录](RESUME.md)。实际顺序为恢复 G2，重建 G1 的 P，R50，配对 R25/R75，利用最后几对释放的 CPU 重建缺失 G1 两端，复核后 qstart6.py 6，低拟合诊断，冻结，一次确认，缓存统计。原工作目录和已揭晓的确认数据不得用于挑选下一批候选。
