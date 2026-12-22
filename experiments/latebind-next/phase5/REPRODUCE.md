# Phase V 第一阶段复现

在 research/latebind-next 分支的 experiments/latebind-next 目录运行。工作副本和 runs/phase5 必须与既有实验隔离。已揭晓确认题只可用于回归。Python 3.12、NumPy 2.3.5，单进程单 BLAS 线程。不要用 -O。完整复建和全部归档建议至少 8 GiB 空磁盘。可把 LB5_CACHE 指向独立持久目录，若不指定则为 runs/phase5/cache。本次云端执行用同一 shell 的临时内存盘缓存和工作区分批转存，不能把缓存当持久档案。

```sh
export PYTHONPATH="$PWD/modern:$PWD/phase2:$PWD/phase3:$PWD/phase4:$PWD/phase5"
export LATEBIND_RUN="$PWD/runs/phase5"
export LB5_RUN="$LATEBIND_RUN"
export LB5_CACHE="$LB5_RUN/cache"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p "$LB5_RUN" "$LB5_CACHE"
```

## 路径一　使用私有归档

将本人可访问的 LB5 压缩包置于独立的 PKG 目录，设置 PKG 为该目录的绝对路径。将私有校验附件解压至同一目录，保留其中的 verify 子目录。仅安装通过验证的包，先核验整包再由安装器核验成员。每个终点包含原词表和完整的紧凑训练状态。未触及的嵌入行按固定初始化还原，之后验证全量 FP32 参数和 Adam 两矩指纹，自动导出独立 model.npz。阶段包包含中间权重。Data 含分区与批次清单，Restart 是 B/11/331 第 128 步断点。Eval 包保存对应模型的开发与确认记录。不要把 PKG 放到源码目录。

```sh
SUMS="$PKG/verify/SHA256SUMS"
(cd "$PKG" && sha256sum -c "$SUMS")
python phase5/archive5.py install "$PKG"
python phase5/verify5.py pair 11 331
python phase5/stats5.py dev
python phase5/stats5.py confirm
python phase5/explore5.py
```

以上统计只读既有端点分数，不重跑神经网络。干净环境重验 128→129 时将 LB5-Data.zip 与 LB5-Restart.zip 也放入 "$LB5_RUN/private/"，另需 B/11/331 的终点包已经安装。执行 python phase5/verify5.py restart。验证会创建临时目录，并更新工作副本中的 reports/recovery.json。

单个模型的推理最少只需安装其终点压缩包。以下示例使用训练时相同的合法地址和特殊标签规则。

```sh
python - <<'PY'
from eval5 import load,free,shared,codec,extract
w=load('V5-H-C-11-331',512)
t='昨天陈雪在广州，今天陈雪在福州。昨天宋雪在青岛，今天宋雪在厦门。小北喜欢看书。'
qs=[(t,n+'今天在哪？') for n in ['陈雪','宋雪']]
for (_,q),(i,j) in zip(qs,free(shared(w,codec(),qs,2))):
    print(q,extract(t,int(i),int(j)))
PY
```

## 路径二　从源代码训练

另建新工作副本。仅把已核验的 vocab.json 放到 LB5_RUN。没有词表时，按 modern/sources.json 下载固定版本的四份原件至 "$LB5_RUN/raw"，遵从各源许可。依次运行如下命令。旧自然文本仅用于重建分词器，模型不会读入。

```sh
python modern/fetch.py --offline
python modern/corpus.py
python modern/scenes.py
python modern/tokenizer.py
sha256sum "$LB5_RUN/vocab.json"
```

正确散列为 cea9e1f7bdad96d159d8047f47682f6ba6e84ceec1690266afcd13cf876be425。仅按本轮单字设置禁用合并。用下列命令新建一次训练，不要和已交付断点混用。保留发布目录快照，避免覆盖原始审计表。测试记录含设备时间，新的 setup.json 将有不同的文件散列。旧数据和旧模型不作初始化。

```sh
mv phase5/reports/setup.json "$LB5_RUN/published-setup.json"
mv phase5/reports/freeze.json "$LB5_RUN/published-freeze.json"
python phase5/data5.py
python phase5/audit5.py
python phase5/train5.py test
python phase5/eval5.py check
python phase5/lock5.py
python phase5/archive5.py Data
python phase5/train5.py single V5-H-B-11-331 8
python phase5/train5.py single V5-H-C-11-331 8
python - <<'PY'
from data5 import *
b,c=[readj(OUT/name(a,11,331)/'curve.json') for a in 'BC']
assert len(b)==len(c)==8 and b[-1]['state']==c[-1]['state']
assert all(x[k]==y[k] for x,y in zip(b,c) for k in ['batch','lr','loss','gn'])
write(REP/'short.json',dict(B=b,C=c))
PY
python phase5/tiny5.py test
python phase5/diagnose5.py test
python phase5/train5.py queue 8
python phase5/verify5.py final
python phase5/archive5.py Restart
python phase5/verify5.py restart
python phase5/eval5.py dev 8
python phase5/tiny5.py first
python phase5/stats5.py dev
python phase5/explore5.py
```

如果 reports/underfit.json 给出某个正式模型名，运行 python phase5/diagnose5.py 加该模型名复核小样本梯度和出错类别。本轮短测为两进程并发，之后训练期间并行进行小样本和开发评测。串行重演时按上面的顺序即可，降低并发只影响计时。滚动开发调度器 pipeline5.py 和 eval5.py dev 二选一。一次只能启动一个训练队列。每 64 步原子保存可续训文件，队列重入按配置散列跳过已完成模型。训练发生故障时先看 runs/phase5 下模型日志和 curve.json，以缓存中的 resume.npz 为准。单跑命令为 python phase5/train5.py single 加模型名，切勿更换总日程或跨臂接续。

## 锁定与内部确认

```sh
python phase5/freeze5.py freeze
python phase5/freeze5.py confirm 8
python phase5/stats5.py confirm
```

冻结后不得改推理脚本、数据与候选。确认途中断线，按原命令重入，已有面板先验散列，仅补缺失项。要从原记录复算请用路径一，勿再执行确认。不要将报告中的文件系统时长当作确定性数值。评价脚本在实际解码后才拿金标做诊断，调试数值差异时先比对参数、编码和正文末状态。

## 归档新运行

Data、Restart 由前述命令生成。每个终点完成后可用 python phase5/archive5.py V5-H-B-11-331 独立打包。最后遍历所有 NAMES，逐一传入名称，以及长训的 Stages-模型名、全套记录的 Eval-模型名和单独的 Diagnostic。每包均先验内部清单再空目录复装。文件名中 Stages 和 Eval 后保留完整 V5-H 前缀。使用许可由本人掌握，完整原件不要发到公开分支。

## 逐题导出和审计

在完整安装后可用下列命令导出未经改写的答案。目标 CSV 必须尚不存在。除输出地址，还按类别列最高分和全地址排名。若分数相同，排名为 1 加严格更高的地址数。每组错误类别的定义见 [数学说明](METHODS.md)。原记录的 z 数组是两行完整端点得分，pred 是实际起止地址，均为从 0 开始且包含特殊标签的地址。还原文本位置需减 2。

```sh
python phase5/export5.py V5-H-B-11-331 512 last dev "$LB5_RUN/review.csv"
python phase5/inventory5.py "$PKG"
python phase5/effects5.py
python phase5/post5.py dev
python phase5/post5.py confirm
```

本轮导出示例包含 2048 条开发记录。前面的双人推理示例实测依次为“厦门”和“厦门”，第一问答错。模型版本不同可能给出不同结果。inventory5.py 的默认模式验证全套原包及成员散列。--shipped 只供持有原始上传凭据的归档者生成私有校验表，复现者无需使用。post5.py 根据原始聚合表排版，不调用模型。spool5.py 是小磁盘环境可选的临时打包队列，只在操作者能逐包持久化并移走已验证副本时使用。
