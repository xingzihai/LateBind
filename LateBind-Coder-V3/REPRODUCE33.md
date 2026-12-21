# V3.3 训练、复测与数据来源

[实际结果](V33.md) · [模型实现](plan33.py) · [预先固定的实验设置](protocol33.json) · [H2 摘要](h2.sha256) · [数据清单](results-v33/manifest.json) · [算法语料调研](DATA-ALGORITHMS33.md) · [Python 数据集与下载地址](DATA-PYTHON33.md)

## V100 主机存储

先在主机及本地 `runs/storage-before-aYHHlIML/` 保存 GPT 和 LVM 元数据并核对 SHA-256。布局备份不含用户文件。预演后用 `growpart` 扩大 `/dev/sda3`，起始扇区仍为 6397952，保留两个启动分区。用 `pvresize` 扩展物理卷，在 `lvextend` 预演后在线扩展根卷与 ext4。原根卷 30.47 GiB、可用约 3.6 GiB，现根卷 176 GiB，`df -h` 容量 174G，扩容后可用 141G，实验后可用 139G。卷组另留约 12.95 GiB。验证了 GPT、LVM、文件系统状态与 V3.2 权重，未重启。复现实验无需再次调整磁盘。

## 架构与训练

- 两模型各 7,137,920 个可训练参数，共用 [V3.2 位置引用编码](REPRODUCE32.md)。最多五个普通位置参数，存在同名词、字符串和局部遮蔽的限制。
- [PlanModel](plan33.py) 从题面前后两半的均值、分隔位置和起答位置取得四个状态。各加入 0.35 倍的归一化词向量，取自现有 ` return`、` for`、` if`、` +`。共享原有查询、记忆和输出投影，循环两次读取提示前缀，残差更新后与签名末五个位置形成九槽记忆。只新增四个整数索引的 32 字节非持久缓冲，无附加输出或中间监督。这些提示词无法证明槽位有固定含义。
- 训练用掩码排除答案。CPU、V100 测试覆盖答案扰动、前缀梯度、增量与整段一致性、批次重排、2,048 长度和缓存。计划在预填充时算一次。Transformer 为原全因果模型，输入、输出预算相同，计算量允许随架构改变。
- 2702、2703、2704 各训练三版。计划版与无计划版共享初始张量，优化器独立。所有模型每步使用相同批次、监督和学习率，轮换执行顺序。预先固定完整性和数值稳定性检查，不按正确率挑种子。2705 重新从头训练计划版和 Transformer，仅终点用于正式对照。
- [训练器](train33.py) 采用确定性数学 SDPA、共享临时空间的 CUDA Graphs、FP16 自动混合精度、FP32 主权重和 AdamW、损失缩放 128、范数裁剪 1、峰值学习率 0.00065。每批预算 4,096 个填充位置，按 16 向上分桶。输入预算按移位后非填充位置累加，短行末尾 EOS 可能计入，完整保留最后一批。监督只覆盖答案及 EOS。
- 每 32 步为 5 步 OpenCodeInstruct、6 步旧练习、5 步新增改写、5 步 OpenCoder、3 步新增外部题，MBPP 训练、配对、步长和新组合练习各 2 步。有放回抽样。每 1,000 步写联合断点，每 1,000 万有效输入保存快照。若中断，可在相同的训练命令加 `--resume`，配置、源码、环境和数据摘要必须匹配。

## 数据筛选

沿用 [V3.2](REPRODUCE32.md) 的 103,593 条记录。只读取公开数据文件，解析 AST，从字面量示例提取输入和期望值。没有运行上游断言。保留普通短函数，统一签名，限制长度与语法，检查位置引用往返，在无网络的隔离进程中复测参考解。

| 读取的训练分片 | 原始行 | 送测 | 入选 | 入选用例 |
|---|---:|---:|---:|---:|
| [SPP verified](https://huggingface.co/datasets/wuyetao/spp) | 29,966 | 5,362 | 4,681 | 14,043 |
| [BigCode Self-OSS-Instruct](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | 50,661 | 92 | 48 | 189 |
| [TinyPython 7B small](https://huggingface.co/datasets/BertilBraun/TinyPython) | 99,904 | 2,809 | 1,621 | 17,019 |
| 合计 | 180,531 | 8,263 | 6,350 | 31,251 |

SPP 与 BigCode 按旧训练与已知测试的题面、规范化函数体及测试结构排除冲突，新增候选每种结构最多两条。SPP 剔除 640 条受限语法、33 条错误、8 条未定义名称。BigCode 剔除 39 条受限语法、5 条错误。TinyPython 无原生单测，根据规格另写独立期望值，每类最多送测 14 条，覆盖 209 种规格，允许同类不同表述，可能存在同义重复或题意与规格不符。上游标注分别为 CC BY 4.0、ODC-By 和 Apache-2.0。修订及归属见[数据调研](DATA-PYTHON33.md)。SPP 实测 SHA-256 为 `d3585aa68d16230b80f03656643d4b15025958df581f8e029d55906fd5adca53`，另两份匹配调研记录。

另对 4,168 条 R1 训练规则各写八种题面，共 33,344 条改写，参考解不变。加上六种各 120 条的组合练习和 6,350 条外部样本，训练池共 144,007 条。逐条排除末尾 EOS 后共 9,894,153 个输入位置，监督目标共 4,712,894 个。新增组合练习和三种开发改写共 816 条参考解，8,736 个用例通过。新改写共享训练用语和运算，底题来自留出的 32 道 R1 同分布题。另有 128 条措辞补测在训练期间确定，单独记录[题集摘要](stress33.sha256)，不进入主评测。

## 重建步骤

在全新仓库副本操作，避免覆盖已有 `runs/v33-100m`。先按 V3.2 复现说明准备 `runs/r1-v1` 与 `runs/v32-100m` 的完整来源、H1 和终点权重。将[固定修订的三个训练分片](DATA-PYTHON33.md)依次放入 `$D/spp.jsonl`、`$D/bigcode.parquet`、`$D/tiny.jsonl`。训练机为 V100 SXM2 16GB，Python 3.14.4、PyTorch 2.12.1+cu126。判分用 Linux x86-64、Python 3.12.3、Bubblewrap。Parquet 转换用 Python 3.11 和 DuckDB 2.0.1。

```bash
set -euo pipefail
V=LateBind-Coder-V3
D=runs/v33-100m
mkdir -p "$D/data"
cp runs/v32-100m/data/{batches.jsonl,external.jsonl,vocab.json} "$D/data/"
run_isolated() {
  python3 -I -S -c 'import sys,runpy;sys.path.insert(0,"LateBind-Coder-V3");runpy.run_path("LateBind-Coder-V3/"+sys.argv.pop(1)+".py",run_name="__main__")' "$@"
}
python3.11 "$V/export33.py" "$D"
python3 "$V/curate33.py" collect "$D"
run_isolated curate33 certify "$D"
python3 "$V/tiny33.py" make "$D"
run_isolated tiny33 vet "$D"
python3 "$V/prepare33.py" make "$D"
run_isolated prepare33 verify "$D"
sha256sum "$D/data/manifest.json"
python3 "$V/test33.py" -v
python3 "$V/prior33.py" "$D"
run_isolated grade33 "$D" new33 prior
python3 "$V/stress33.py" make "$D"
python3 "$V/stress33.py" prior "$D"
run_isolated stress33 grade "$D" prior
```

本次补测在训练过半时固定，重放时可以提前生成。若入选数或摘要变化，检查文件修订、Python 版本及超时记录。训练只使用 `data/{manifest.json,batches.jsonl,external.jsonl,additions.jsonl,vocab.json}`。GPU 主机需要 V2 和 V3 源码、`runs/r1-v1/control/train.jsonl`、开发和回归集以及计时题集，项目根目录需有 `.venv`。按阶段在对应主机执行，根目录与变量配置一致。H2 答案与用例仅存储在判分端，向 GPU 传输脚本时排除 `h2/` 和结果目录。

```bash
# GPU 主机
bash "$V/run33.sh" "$D" seeds
# 取回 seeds.status、seed-* 生成及日志、设置和摘要，在判分机执行
run_isolated grade33 "$D" dev32,new33 seed-2702 seed-2703 seed-2704
python3 "$V/gate33.py" "$D"
# GPU 主机
bash "$V/run33.sh" "$D" long
# 取回终点设置和摘要，确认达到目标后在判分机执行
python3 "$V/blind33.py" "$D" "$V/h2/holdout-v2.jsonl"
# 仅把 h1-prompts.jsonl 和 h2-prompts.jsonl 传给 GPU 主机，在 GPU 主机执行
bash "$V/finish33.sh" "$D"
# 取回全部生成、日志、speed32、断点、权重及快照，在判分机完成
run_isolated grade33 "$D" dev32,new33,reg32,legacy32,h1,h2 long
run_isolated grade33 "$D" traffic32
python3 "$V/audit33.py" "$D"
python3 "$V/stress33.py" long "$D"
run_isolated stress33 grade "$D" long
python3 "$V/ablate33.py" "$D"
run_isolated grade33 "$D" dev32,new33 cpuon off
bash "$V/snapshot33.sh" "$D" "$D"/long/snapshot-????????.pt
for file in "$D"/long/snapshot-????????.pt; do
  run_isolated grade33 "$D" dev32,new33 "$(basename "$file" .pt)"
done
python3 "$V/monitor32.py" "$D"
python3 "$V/verify33.py" "$D" seed-2702 seed-2703 seed-2704 long
python3 "$V/errors33.py" "$D"
python3 "$V/review33.py" "$D"
```

[判分](grade33.py)核对题集、词表和判分器摘要，逐题核查提示、token 反解与原文。候选程序仅在无网络的 Bubblewrap 进程运行，根目录只读，只挂入必要 Python 运行时、动态库和冻结的 V2 判分器。按许可语法、每用例 35 ms 限制评分。候选无重采样、修复或筛选。贪心生成最多 128 token，EOS 单独计数。

[并发脚本](speed33.py)沿用 V3.2 的计时目录名 `speed32/` 以复用判分。使用 FP32、交替顺序、预热和 GPU 同步。固定长度、自然结束和正确请求吞吐分别统计。计时题六轮逐份核验并执行单测，只将生成过程计入用时。另测合成长输入预填充耗时、额外分配峰值与逻辑缓存。

## 本地查看和推理

配套 [推理包](https://github.com/xingzihai/LateBind/releases/download/coder-v3.4-research/LateBind-Coder-V33-inference.zip)包含两个终点权重、词表、清单和最小推理源码。解压到空目录后在该目录运行下例，或直接在已有运行目录的仓库根目录执行。默认 CPU，需 Linux 和 PyTorch。`--symbolic` 显示模型实际预测的参数位置，程序只打印文本。

```bash
python3 LateBind-Coder-V3/generate33.py \
  "Use only entries of values that are at least 23 and not divisible by 2. Give a list of values plus 10." \
  --sig "def solve(values):" --symbolic
```

运行 `python3 LateBind-Coder-V3/archive33.py package` 打包本地推理副本。全部核验后执行 `python3 LateBind-Coder-V3/archive33.py release` 更新可读报告与[原始实验记录](../research/V3.4/raw/v33-100m/)。原始记录按文件归档，推理包另存 GitHub Release。模型输出未经信任，勿在普通终端直接执行。
