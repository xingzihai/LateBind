> 历史执行记录。当前研究已冻结并完成唯一确认。请使用 [最终复算说明](REPRODUCE.md)，不要再次运行下文的冻结和确认命令。

# Phase VI 公开复算、私有恢复与续跑

工作分支 research/latebind-next。从仓库的 experiments/latebind-next 运行，使用干净工作副本。当前报告对应完整 G1、G2 两端开发网格，**不需要也不要为了复算开发结果而开启确认**。任务提交 d9221adbd794639cb13dc81c97a2116073b20caf。首个正式更新前的训练锁 26d39276e762eb12b70506928a1d2f43b39ba865。可比对 reports/inputs.json、reports/lock.json 与原 Git 对象。旧研究线保持独立。

## 公开统计回归

```sh
node phase6/g1dev.mjs
node phase6/coredev6.mjs
```

只读公开 dev.csv、geometry.csv，对 G1 的全 16 配对，重算逐单元、因素、绝对敏感性、同期和跨期 Pearson 相关，并对照五张 reports/g1-*.csv。单元值以严格命中的分子存储。--write 只用于另一个工作副本重建这些表。G1 的 Node 回归通过。coredev6.mjs 再读取两个 b21、b22 前缀的 G2 分表与 G1 的 dev、geometry、curve、timing，按单元核验并复算 11 张 core-*.csv。读取原版已提交表，不要先覆盖源表。完整网格统计在 V8 中按 GitHub 原始字节执行与回读核对，含文件 I/O 的 Node 命令尚未在离线后的宿主 shell 测试。

## 运行配置

CPU，Python 3.12、NumPy 2.3.5，禁用 -O，BLAS 单线程。并发上限按可用内存下调。每个训练进程实测峰值约 664 MiB。完整五臂与逐题归档若同盘保留恢复副本和压缩包，建议预留至少 50 GiB。断点只在受控私有空间保存。不要让多个队列写同一单元。

```sh
export PYTHONPATH="$PWD/modern:$PWD/phase2:$PWD/phase3:$PWD/phase4:$PWD/phase5:$PWD/phase6"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export LATEBIND_RUN="$PWD/runs/phase6"
export LB6_RUN="$LATEBIND_RUN"
export LB6_CACHE="$LB6_RUN/cache"
mkdir -p "$LB6_CACHE" "$LB6_RUN/private"
test -d "$LB6_RUN/original" || cp -r phase6/reports "$LB6_RUN/original"
python -c 'from train6 import verify_lock;verify_lock()'
python phase6/prior6.py
```

使用持久 LB6_CACHE 最简单。具体云端为 9 逻辑 CPU、约 9.73 GiB RAM、工作区先后余约 1.4、3.0 GiB，用同一进程会话的临时内存盘缓存和 LB6_MIRROR=1。滚动镜像只覆盖最近完整训练状态，不覆盖所有快照或逐题记录。每 64 步检查点原子替换，128、256、384、512 保存可重算状态。128 的 P 包与 R 臂配套。中间两次在 R 包中有单独的权重。512 的 resume.npz 含参数和双矩，未更新的嵌入行从确定性初值恢复并校验全模型指纹。分段批次由固定种子完全生成，模型没有随机训练层。避免以原工作区有 done.json 推断内存盘尚在。

## A　使用已有私有包

在隔离目录收集本人有权访问的本次 LB6-*.zip，PKG 指向该目录的绝对路径。先核对保存回执的字节数和整包 SHA-256，再由安装器按内部清单核对。不要混入临时 part 文件或旧阶段资产。外部原件始终另存。包名 G1C2P1I61O2-R100 表示组批、语料、姓名池、初始化、整批顺序、比例。G1 需要 Data、16 个 P、首个 testP、16 个 R0 和 16 个 R100。G2 用第二批 LB6B-Data.zip、16 个 LB6B-G2 的 P、16 个 R0、16 个 R100。不要混用第一批未完成的 G2 前缀，日志计时与后一批不同。通用安装器按 LB6-*.zip 选取，在 PKG 暂存副本上将 LB6B- 改为 LB6-。两批 Data 的原始数据哈希一致，只装一份。安装前确保空目录，原子校验拒绝覆盖冲突路径。

```sh
python phase6/archive6.py install "$PKG"
python phase6/recovery6.py R0
python phase6/recovery6.py R100
python phase6/dev6.py
```

上面 dev6 仅在已安装的终点构成完整网格时运行，P 前缀不算终点。它不调用新确认。第 128→129 步会重放一次，分别比对批次、损失、梯度、学习率和全部模型与矩指纹。archive6.loadmodel 按名从恢复包生成可用权重。私有 dev/阶段-面板.npz 保存原 FP32 端点 z 及 pred，可由 score6.examples、free 和 summarize 重算。下面仅重放一例已有开发推理。

```sh
python - <<'PY'
from score6 import *
n='G1C1P1I61O1-R0'
r=examples(n.split('-')[0],'rect4','dev')
with np.load(CACHE/n/'dev/512-rect4.npz') as f:
    pred=free(f['z'])
    assert np.array_equal(pred,f['pred'])
    print(r[0][:3],extract(r[0][0],*map(int,pred[0])))
PY
```

若原运行目录还在，先复制工作区作备份。优先完全安装已归档包。若仅有 rolling/模型名.npz，在新的隔离副本中核对 train6.restore 返回的 meta.name、全状态散列和锁以后，放入对应缓存子目录命名 resume.npz，同时保留已产生的快照与评测材料。若跨过评测步但缺少对应记录，不得跳过该阶段，先从更早的完整副本或同种子重放至该步并核对日志。本次恢复已重新完整归档 G2。单次离线恢复用 recover6.py 还需要本机私有回执和原 curve.json，属于暂存副本回读工具，不替代通用安装器。

### 空间受限时的可选精简安装

使用另一干净副本，保留原包名，不改前缀。依次把已有的 LB6-Data.zip 或 LB6B-Data.zip、G1 的 LB6-G1 开头压缩包、G2 的 LB6B-G2 开头压缩包传给 `python phase6/compact6.py 路径`。入口按内部清单和全模型指纹解包，保留后续分叉用的 P 完整状态与各臂末次模型，保留各阶段统计，省略可从原包恢复的开发原始分数和中间权重。只用于空目录且私存原件始终可用的情形。精简后勿再用 service 或重复打包这些精简副本。上方读取开发逐问示例需先完整安装对应原件。该入口在离线后编写，未做整机实测，优先使用已验证的通用安装器。

## B　从头生成

另取全新副本。只需将匹配的 vocab.json 放在 LB6_RUN。缺词表时按 modern/sources.json 的四个固定版本获取原件，放入 LB6_RUN/raw，依各自许可使用，依次执行 modern/fetch.py --offline、modern/corpus.py、modern/scenes.py 和 modern/tokenizer.py（均以 python 调用）。词表 SHA-256 为 cea9e1f7bdad96d159d8047f47682f6ba6e84ceec1690266afcd13cf876be425。仅关闭合并，保留原索引和字节回退。无需旧模型。

```sh
python phase6/data6.py
python -c 'from train6 import verify_lock;verify_lock()'
python phase6/step6.py
python phase6/train6.py 1 1 R0,R100 8
python phase6/train6.py 1 2 R0,R100 8
python phase6/dev6.py
```

工程测试用非正式初值 89，先检查梯度、位置、因果前缀与 16 步，再延伸至实际跨段重放。所有计时都会改变。正常训练队列按状态重入。命令只写当前副本，不自动发布。重新训练的跨硬件 FP32 舍入未保证逐位相同。

## 两端完整复现和后续待办

```sh
python phase6/train6.py 2 1 R0,R100 8
python phase6/train6.py 2 2 R0,R100 8
python phase6/dev6.py diagnose
```

G1 和 G2 两端已有的模型装齐后可跳过训练，直接从 dev6.py diagnose 开始。先把工作区中的公开 reports 原样备份到新运行目录 original。若重建 G1 可用 audit6b.py 1 1 与 audit6b.py 1 2 比较 16 步汇总和阶段记录，计时不比较。上限以真实资源判断。先完成两端，随后可在每个 g、c 上按顺序执行以下两层。每层先完成所有单元，只有资源足够时才进入下一层。使用完整的 P 断点，不能拿 R0 的末次继续。

```sh
for g in 1 2; do for c in 1 2; do python phase6/train6.py "$g" "$c" R50 8 || exit 1; done; done
for g in 1 2; do for c in 1 2; do python phase6/train6.py "$g" "$c" R25,R75 8 || exit 1; done; done
python phase6/dev6.py diagnose
```

核对 reports/gate.json，仅在触发并有足够完整预算时运行 `python phase6/query6.py 6`，再运行 `python phase6/dev6.py diagnose`。Q1/Q2 必须完整各 8 个。训练前不要启动确认。确认前再次人工或脚本核对同一配对网格、实际状态、所有已选候选、源文件哈希、故障记录和归档情况，冻结后不再更改评估代码或添加候选。以下仅供后续正式一次性确认。

```sh
python phase6/freeze6.py freeze
python phase6/freeze6.py confirm 6
python phase6/stats6.py
python phase6/analysis6.py
```

已有 freeze.json 不得再冻结。中断只按同一名单补缺失确认面板，既有分数核验后重用。统计重跑只读原分数。预登记的 10000 次抽样和身份贡献在 stats6.py，未揭晓前没有对应区间。检查最终模型数、各臂配对和实际完成状态，不能凭已有公开表拼凑缺失结果。

## 归档

在正常持久磁盘环境逐项执行 `python phase6/archive6.py Data`、`python phase6/archive6.py G1C1P1I61O1-P` 等，覆盖全部 P、testP、各已训练臂及诊断。确认后使用 Confirm_ 加模型名，例如 `python phase6/archive6.py Confirm_G1C1P1I61O1-R0`。私存前核验包内清单、恢复状态和原解码。保存整包 SHA-256 和回执。service 是小盘临时缓存的配套工具，只供有单独私有转存及验证回执的调度者使用。不可将受限文本、私有包、链接、指纹清单或工作目录加入 Git。
