# 干净环境复现

命令从分支 research/latebind-next 的 experiments/latebind-next 执行。依赖同一仓库相邻的 modern、phase2、phase3、next.json。使用 Python 3.12 与 NumPy 2.3.5、CPU。完整复建建议预留 5 GiB 以上磁盘，按实际内存降低并发。全部脚本用 assert 做校验，勿加 -O。使用新工作副本，避免覆盖已交付结果。

```sh
export PYTHONPATH="$PWD/modern:$PWD/phase2:$PWD/phase3:$PWD/phase4"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LB4_RUN="$PWD/runs/phase4"
mkdir -p "$LB4_RUN"
```

## 已有私有原件

PKG 指向只含本次 LB4 压缩包的目录。模型包均包含相同的 vocab.json。历史完整校验表中的 sha 为 ZIP 内 model.npz 的 SHA-256，full 为恢复全部 FP32 张量后的指纹。模型名中的 mean 为基础地址方案，最后的附加后缀标记消融。每份私有数据解包时先校验内部清单。文件同名但内容不同将停止。原始 Adam 三卷拼成一个第 64 步检查点。验证断点会在临时目录训练后半程，并重写工作副本的报告记录。

```sh
export LATEBIND_RUN="$LB4_RUN"
python phase4/private4.py install "$PKG"/LB4-*.zip
python phase4/score4.py export read-mean-H-11-331 dev last "$LB4_RUN/review.csv"
python phase4/recover4.py "$PKG"
```

导出的文件必须尚不存在。可选分区为 dev、confirm，面板可从各模型目录下的 index.json 读取。导出脚本逐题检查原始字符串命中，保留截断、空答与错误标点。只有一份模型包时也可单独试运行。

```sh
python - <<'PY'
from score4 import load,infer,prepare,legal
from address import extract
w=load('read-mean-H-11-331')
t='昨天陈雪在广州，今天陈雪在福州。昨天宋雪在青岛，今天宋雪在厦门。小北喜欢看书。'
pairs=[(t,p+'今天在哪？') for p in ['陈雪','宋雪']]
a,b=legal(len(t)+2)
for (s,e),(_,q) in zip(infer(w,'read-mean-H-11-331',prepare('char'),pairs),pairs):
    i=(s[a]+e[b]).argmax()
    print(q,extract(t,a[i],b[i]))
PY
```

从原始记录重建统计表时无需再进行神经网络评测。使用正式分支的 freeze.json。第一次运行后再用 literal4 与 cross4 对原始数组核验。

```sh
for split in dev confirm; do
    python phase4/analyze4.py "$split"
    python phase4/probe4.py report "$split"
    python phase4/literal4.py "$split"
    python phase4/cross4.py "$split"
    python phase4/summarize4.py "$split"
    python phase4/diagnosis4.py "$split"
    python phase4/localize4.py "$split"
done
```

## 从头训练和开发

另开新工作副本，设置开头的变量。先从任一正式模型包或 Phase III Pilot 包只取 vocab.json 放进 LB4_RUN 并设置 LATEBIND_RUN 指向它。也可直接使用已恢复的 runs/modern/vocab.json，取消 LATEBIND_RUN。仅有源码时先按 [Phase III 恢复指南](../phase3/REPRODUCE.md) 找回同一词表。程序会比对原有散列。若要重演旧资产检查，运行 python phase4/history4.py 历史包目录。14 个旧档案不是新训练的依赖。

```sh
# 保存发布版，避免覆盖原始冻结清单
mv phase4/reports/freeze.json "$LB4_RUN/published-freeze.json"
python phase4/data4.py
python phase4/panels4.py
python phase4/train4.py check
python phase4/rules4.py dev
python phase4/train4.py pilot 2
python phase4/train4.py rest 5
python phase4/fork4.py read-mean-D-11-331
python phase4/dispatch4.py
python phase4/probe4.py report dev
```

dispatch4.py 在核心训练后调度开发评分、32 簇小样本诊断、Multi 与 Attention 主干、满足条件时的 X/Y 覆盖以及开发分流。只在已由别的进程处理时才传入外部模型名，否则会等待。工作副本中若已有 core-fit.csv，调度器保留它；另运行 python phase4/analyze4.py train 新标签 模型名列表可重新导出训练轨迹。实际队列先在 11/331 试跑，再执行其余 10 次。中断后按 [恢复记录](RECOVERY.md) 做过一次严格重放，replay4.py 仅供故障复查。首次复建不用额外重复这一过程。

每次训练独立运行 python phase4/train4.py single 模型名 即可从当前 resume.npz 恢复。主训练每 32 步落临时断点，完成后清除该次临时副本，保留 H/11/331 第 64 步断点。默认训练与评测并发适用于本次服务器，较小环境可串行运行入口。开发路由见 reports/route.json 和 reports/branch.json。已揭晓的确认分区只能用于回归。

## 本轮分流后续命令

在上一步完成后查看 branch.json。本轮触发 Y 对照上的标量门。只在相同条件下重演。以下在新的工作副本内执行，冻结工具拒绝覆盖已有冻结文件，确认评分器校验开发记录与源文件。恢复中断时再次运行 confirm，已经通过散列校验的面板会跳过。

```sh
python phase4/head4.py
python phase4/gate_tiny4.py
python phase4/freeze4.py freeze
python phase4/analyze4.py dev
python phase4/literal4.py dev
python phase4/cross4.py dev
python phase4/summarize4.py dev
python phase4/diagnosis4.py dev
python phase4/localize4.py dev
python phase4/freeze4.py confirm
python phase4/literal4.py confirm
python phase4/cross4.py confirm
python phase4/summarize4.py confirm
python phase4/diagnosis4.py confirm
python phase4/localize4.py confirm
```

在本次运行中，部分已训练模型的开发评分提前排入空闲 CPU，仍按同样的面板和指纹完成。首次训练归档用 private4.py pack 加模型名，Adam 参数将断点分卷。打包逐题记录用 python phase4/private4.py pack records。完整核验用 python phase4/verify4.py "$PKG"，OUT 中需先安装完成，临时目录留足空间。不要把私有包和导出记录提交 Git。

## 对应归档与核验边界

私人文件库索引列出所有 46 份压缩包。对 44 个外层散列完整的持久化包，可在存放它们的目录用 sha256sum -c 加本目录 SHA256SUMS 的绝对路径核对。另两份按 [异常记录](RECOVERY.md) 核验内部 model.npz。切勿拿 reports/audit.json 中恢复重放得到的 15 个外包散列去验证首次上传版本。

|文件|用途|
|---|---|
|LB4-模型名.zip|共 40 包，含词表、压缩权重、曲线、配置与训练探针。恢复未出现过的嵌入行需要原初始化算法和种子|
|LB4-Adam0.zip、LB4-Adam1.zip、LB4-Adam2.zip|H/11/331 第 64 步整套续训状态，三个分卷缺一不可|
|LB4-CoreDev.zip|核心 12 个模型的开发评分|
|LB4-dev1.zip|其余开发评分、三个数据分区、规则记录等|
|LB4-confirm1.zip|33 个模型的确认评分|

从头运行训练时要在完整归档前另行执行以下命令以装包代表性断点。先前的模型包已由调度器创建。若仅从归档恢复，跳过本命令。

```sh
python phase4/private4.py pack Adam
```

对既有包完整复查时，安装目标必须是全新的空目录。尽管目标为空，私有包源目录仍要保留。安装后可运行以下纯校验命令。会覆盖工作副本的本地归档审计，请先保留发布版。

```sh
python phase4/verify4.py "$PKG"
```

已在空目录试装 H/11/331 及三个记录包，开发和确认 last 各导出 2048 问，上述示例输出依次为福州、厦门。公开数据只有脚本生成的合成题、汇总、种子、散列和有限真实样例，完整权重和逐题数组需要所有者授权访问。
