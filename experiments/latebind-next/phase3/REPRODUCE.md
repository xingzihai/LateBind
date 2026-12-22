# 干净环境复现与恢复

进入研究分支的 experiments/latebind-next。Python 3.12、NumPy 2.3.5，CPU 单进程单 BLAS 线程。命令默认从实验根目录执行。建议完整重建预留至少 3 GiB 空间、10 GiB 内存，按资源减小 workers。先核对 SHA256SUMS。仅使用可信来源，校验分支和文件后再运行。使用独立工作副本以免覆盖报告。当前确认分区已经使用，后续重演仅算回归。

## 两条入口

1. 私有恢复。将交付的压缩包放在本机单独目录，设置环境变量 PKG 为该目录的绝对路径。训练包带有相同的原词表。首次使用新的工作目录。安装时解出数据，不写入 Phase II。安装所有模型包及记录包后可直接重算表格，无需重复训练或打开确认评分入口。
2. 源码重建。若只有源代码，先按 [Phase II 的数据步骤](../phase2/BACKENDS.md) 生成 runs/modern/vocab.json。也可从原私有 Phase II Data 包只取 vocab.json。Phase III 不使用真实文章、旧权重或旧标签训练。没有 PKG 时跳过安装步骤，改用下文源代码训练。使用与原始实验一致的 Python、NumPy 和 CPU 数学库才可能逐位重放。

```sh
export PYTHONPATH="$PWD/modern:$PWD/phase2:$PWD/phase3"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export LB3_RUN="$PWD/runs/phase3"
mkdir -p "$LB3_RUN"
# 私有恢复才执行以下命令
export LATEBIND_RUN="$LB3_RUN"
(cd "$PKG" && sha256sum -c "$OLDPWD/phase3/SHA256SUMS")
for bundle in Pilot Seed23 Seed47 Timing Joint Order Records; do
  python phase3/pack3.py install "$PKG/LateBind-Next-III-$bundle.zip"
done
python phase3/records3.py read-mean-B-11-331 dev novel runs/export.csv
python phase3/analysis3.py dev
python phase3/analysis3.py confirm
python phase3/tables3.py dev
python phase3/tables3.py confirm
```

导出的 CSV 必须使用尚不存在的新文件名。phase3/pack3.py 读取模型包时用初始化种子还原未更新的词嵌入行，随后核对完整 FP32 参数指纹。对权重不做半精度舍入。只需推理时，先安装对应权重包，然后可用以下示例。records 包内含三份合成分区、推理诊断数组和数值日志，不含真实语料。

```sh
python - <<'PY'
from score3 import load_weight
from address import prepare,inputs,objective,extract
w=load_weight('read-mean-B-11-331')
t='昨天林明在北京，今天林明在上海。小东喜欢看书。昨天苏晴在南京，今天苏晴在杭州。'
questions=['林明今天在哪？','苏晴今天在哪？']
b=inputs(prepare('char'),[(t,q) for q in questions])
for q,pos in zip(questions,objective(w,'read',b,offset='mean')):
    print(q,extract(t,*pos))
PY
```

## 从头训练

用另一份干净工作副本，设置同样的 PYTHONPATH 与线程数。若使用原来 runs/modern 下的词表，取消 LATEBIND_RUN。LB3_RUN 默认值为 runs/phase3。主干流程不依赖外部网络。复建时可先把已有的 phase3/reports/freeze.json 移到工作副本外备查，保留正式分支原件。冻结工具拒绝覆盖已有锁。新的开发决策若不再满足门槛，应保留差异，不能在看过确认结果后调整条件。

```sh
python phase3/p3data.py
python phase3/checks.py
python phase3/simple3.py dev
python phase3/queue3.py train read-mean-A-11-331 read-mean-B-11-331 --workers 2
python phase3/queue3.py train main --workers 6
python phase3/queue3.py dev main --workers 5
python phase3/queue3.py train multi-next-B-11-331-tiny attention-next-B-11-331-tiny --workers 2
python phase3/inspect3.py multi-next-B-11-331 attention-next-B-11-331 multi-next-B-11-331-tiny attention-next-B-11-331-tiny
python phase3/queue3.py train extra --workers 6
python phase3/queue3.py dev extra --workers 6
python phase3/analysis3.py select
# 以下是本轮实际触发的 C 和竞争分支
python phase3/queue3.py train c --workers 3
python phase3/queue3.py dev c --workers 3
bash phase3/joint.sh
python phase3/queue3.py train repeat --workers 5
python phase3/queue3.py dev repeat --workers 8
python phase3/freeze3.py freeze
python phase3/analysis3.py dev
python phase3/tables3.py dev
python phase3/freeze3.py confirm
python phase3/tables3.py confirm
```

训练脚本自动跳过已完成且指纹一致的任务，前提是本地仍有 model.npz。使用打包后的副本时先安装模型包。批次 907 只重排 331 的 128 个批次。训练曲线用 `python phase3/training_report.py 新标签 模型名列表` 汇总。临时保存频次不影响计算，默认每 32 步，运行中有充足磁盘时可用 --every 16。额外时机实验和第二、三初值部分使用 64。小样本、C、联合头与额外顺序在低磁盘条件下只保存最终权重和每 16 步的历史。若没有临时断点，重跑将从同一初值重建该次训练。不同试验之间不继承权重。

## 核验检查点和旧包

Timing 包保留 read-mean-B-11-331 的 mid.npz，含第 64 步参数、Adam 两个矩、历史和指纹。安装 Pilot、Timing 与 Records 后运行 `python phase3/recover3.py`，在干净临时目录复算后 64 步并逐项对比损失、梯度范数和最终张量。若需验证 Phase II 七个包，将它们放入同一目录，运行 `python phase3/preserve.py 旧包目录`。文件系统是否保留存储标记与传输方式有关。

独立确认前应对照 [freeze.json](reports/freeze.json) 和 [协议](PROTOCOL.md)。冻结命令保存输入指纹、51 个候选、代码散列、开发摘要与确切运行入口。确认按面板原子落盘，中断后只恢复未完成文件。复用一份已见的合成确认集不能产生新的独立证据。
