# V3.4 训练与验证

[实验结论](V34.md) · [冻结协议](protocol34.json) · [训练清单](results-v34/manifest.json) · [新数据来源](DATA-ALGORITHMS34.md) · [算法改写素材](DATA-PYTHON34.md) · [训练设置](results-v34/settings.json)

## 怎样验证内部计划

[结构标签](labels34.py)来自对参考解的静态解析。八个位置依次为首条 return 的外层形式、源码中最先出现的二元运算或复合赋值、首个比较、前三个整数常量节点、先后读取的两个不同形参位置。整数限定 0 至 100，超范围单列，负号是单独的语法节点。缺失记为 none。返回变量无法直接推断类型，记为 variable。没有执行程序来抽取这些字段。

[计划模型](plan34.py)在第二层后用词表最后八行充当查询，复用 query、memory 和 bind。每个查询只能读题面与签名，位置掩码排除答案。和词表中的另 112 行计算分类分数，各位置屏蔽不适用的类别。分类概率加权这些已有词向量，构成八个额外槽，再与原九槽合并。17 槽在预填充时生成一次。模型预测的分布参与代码生成。标签仅用于辅助交叉熵，权重 0.2，未用教师计划替换预测，也没有额外输出步骤。词表原有的语言建模功能仍在，分类器与词向量互相影响。

四臂短训对照均为 7,137,920 个可训练参数。LateBind 的三臂从同一组初始权重开始，分别为监督计划、同结构但辅助损失为零、保留原九槽且无计划。Transformer 为原全因果对照，无辅助计划损失。训练张量在图入口附带八列，先切除这八列再把输入交给模型，监督计划版才读额外标签计算损失。批次哈希覆盖输入、答案目标和计划目标，预算排除这八列。故两种主模型参数量、代码监督和输入相同，额外监督和计算成本有区别。三种子后只有监督计划版与 Transformer 使用独立种子 2705 做完整长训，无法据此分离长训中的数据与结构效应。

可核验字段只是参考实现的结构摘要。等价算法、语法次序和作用域遮蔽会影响匹配。八个字段全对不保证程序正确。主判据为原始代码在隔离环境通过全部测试。计划中的空字段也计分，尤其单参数题的第二形参常为空。未监督版的类别没有对齐训练，因此其数字类别不适合直接解读为语义计划。

## 数据与验证

先按 [V3.3 复现说明](REPRODUCE33.md) 准备完整的旧来源和权重。V3.3 的 144,007 条记录重新编码并逐条匹配旧序列，验证顺序、数量与重复次数，附上结构标签。新增外部训练记录只读数据字段与字面测试，不运行数据集脚本或原始断言。先按项目的短函数、词表和签名限制筛选，再对已知开发集、回归集和训练语料去重。以下数字均为本项目实际筛选结果。

| 来源 | 原始行 | 最终送测 | 全过入选 | 入选用例 |
|---|---:|---:|---:|---:|
| [AceCode-87K 首个训练分片](https://huggingface.co/datasets/TIGER-Lab/AceCode-87K) | 7,923 | 576 | 401 | 7,374 |
| [OpenCoder educational_instruct](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2) | 118,278 | 3,568 | 3,321 | 10,782 |
| [TinyPython 7B small](https://huggingface.co/datasets/BertilBraun/TinyPython) | 99,904 | 2,842 | 724 | 9,152 |
| 合计 | 226,105 | 6,986 | 4,446 | 27,308 |

- AceCode 取训练首片，按上游通过率和多模型实现共识排序，静态提取 1,051 条候选，跨库去重后复测 576 条。入选 401 条中 296 条具备多模型同实现记录。[逐题来源](results-v34/ace-provenance.jsonl)。[转换脚本](ace34.py)记录首片摘要和路径。
- OpenCoder 从 V3.2 已下载的分片中排除旧批次，筛更短、未重复的实现。TinyPython 没有附带单测，用[独立规则](variants34.py)构造边界测试，入选覆盖 248 个规格组合。题面与规格仍可能有偏差。三种来源上游许可标注依次为 MIT、MIT、Apache-2.0，详情见调研记录。[入选 ID](results-v34/external-ids.jsonl)
- [自编组合练习](compose34.py)共 15 组、973 条，使用独立计算方法验算。再对 4,168 个训练规则各造 12 种表述，共 50,016 条。改写沿用既有参考答案。[四种新问法](phrases34.py)留给同分布开发集的 32 道题，其中有 16 对边界条件变体。四种风格未用于训练，部分词语和运算与训练共享。组合练习和新开发题 1,101 个参考解通过 11,778 个用例。
- 共 199,442 条记录，含大量同题改写。未计每行末尾 EOS 的输入共 13,909,798 个，答案监督 6,150,645 个。有放回采样，1 亿有效输入包括重复记录。未在训练前接触 H3 内容，终点后对全部训练记录做[重叠检查](results-v34/overlap.json)。

## 从源码重放

在仓库根目录的新副本中运行，避免覆盖已完成的实验。判分机为 Linux、Python 3.12.3 与 Bubblewrap，Parquet 转换用 Python 3.11 和 DuckDB 2.0.1。GPU 机为 Tesla V100 SXM2 16 GB、Python 3.14.4、PyTorch 2.12.1+cu126，项目根目录有 `.venv`。保留 `runs/v32-100m/educational.jsonl`、`runs/v33-100m/tiny.jsonl` 和旧版训练、测试与词表来源。若数据版本或超时导致摘要不同，先检查筛选记录。

```bash
set -euo pipefail
D=runs/v34-100m
V=LateBind-Coder-V3
mkdir -p "$D/data" runs/v34-ace
cp runs/v33-100m/data/vocab.json "$D/data/"
run_isolated() {
  python3 -I -S -c 'import sys,runpy;sys.path.insert(0,"LateBind-Coder-V3");runpy.run_path("LateBind-Coder-V3/"+sys.argv.pop(1)+".py",run_name="__main__")' "$@"
}
python3 "$V/parent34.py" "$D"
python3 "$V/variants34.py"
run_isolated vet34 "$D"
python3 "$V/curate34.py" collect "$D"
run_isolated curate34 vet "$D"
python3 "$V/prepare34.py" stage "$D"
run_isolated prepare34 verify "$D"
curl -fL 'https://huggingface.co/datasets/TIGER-Lab/AceCode-87K/resolve/main/data/train-00000-of-00011.parquet' -o runs/v34-ace/train-00000-of-00011.parquet
python3.11 "$V/ace34.py"
run_isolated prepare34 ace "$D"
python3 "$V/prepare34.py" pack "$D"
sha256sum "$D/data/manifest.json"
python3 "$V/test34.py" -v
python3 "$V/prior34.py" "$D"
run_isolated grade34 "$D" novel34 prior
```

按主机分段执行。GPU 机只要两代源码、协议和摘要，`$D/data/` 下的四个文件，dev32、new33、extra33、novel34、reg32、legacy32、traffic32 及 `runs/r1-v1/control/train.jsonl`。不传 H3 答案、用例或生成器。实际远端用独立的 V34 源码目录，脚本按相对路径寻址。每批约 4,096 个填充位置，按长度分桶。有放回采样周期见 [train34.py](train34.py)。沿用 V3.3 的确定性数学注意力、CUDA Graphs、FP16 自动混合精度与 FP32 主权重。输入按移位后的非填充位置累计，完整保留末批。每 1,000 步写联合断点，每 1,000 万有效输入保存快照。若中断，使用相同训练命令加 `--resume`，必须保持原有代码、环境、数据与配置。

```bash
# GPU
bash "$V/run34.sh" "$D" seeds
# 把 seeds.status、生成、设置、摘要及日志复制回判分机
run_isolated grade34 "$D" dev32,new33,extra33,novel34 seed-2702 seed-2703 seed-2704
python3 "$V/gate34.py" "$D"
python3 "$V/metrics34.py" "$D" seed-2702 seed-2703 seed-2704
# GPU
bash "$V/run34.sh" "$D" long
# 取回 long/settings.json 与 long/summary.json，终点核实后在判分机执行
python3 "$V/blind34.py" "$D" "$V/h3/holdout-v3.jsonl"
# 仅复制三个 *-prompts.jsonl 到 GPU 主机，在 GPU 执行
bash "$V/finish34.sh" "$D"
# 将全部权重、快照、日志、模型输出和 speed32 目录取回判分机
run_isolated grade34 "$D" dev32,new33,extra33,novel34,reg32,legacy32,h1,h2,h3 long
run_isolated grade34 "$D" traffic32
run_isolated grade_mixed34 "$D"
python3 "$V/audit34.py" "$D"
python3 "$V/ablate34.py" "$D"
run_isolated grade34 "$D" dev32,new33,extra33,novel34 cpuon off rotate
bash "$V/snapshot34.sh" "$D" "$D"/long/snapshot-????????.pt
for file in "$D"/long/snapshot-????????.pt; do
  run_isolated grade34 "$D" dev32,new33,extra33,novel34 "$(basename "$file" .pt)"
done
python3 "$V/monitor32.py" "$D"
python3 "$V/verify34.py" "$D" seed-2702 seed-2703 seed-2704 long
python3 "$V/test_mixed34.py" "$D"
python3 "$V/review34.py" "$D"
python3 "$V/archive34.py" package
python3 "$V/archive34.py" release
```

[判分器](grade34.py)逐题核对提示、签名、输出 token 反解和原文。程序只在无网络、无项目文件的 Bubblewrap 环境执行。V2 白名单、资源约束、每用例 35 ms 超时均保留。贪心一次，最多 128 输出 token。未修复、重采样或按结果筛选。结构标签与整题通过分别统计。快照与推理干预用 CPU，正式终点和短训用 V100。

[并发测试](speed34.py)保留 `speed32/` 路径，以便与旧版使用同一等长判分协议。单进程 FP32 预热后交替六轮。固定输出、自然请求、正确请求吞吐分开计算。正确请求计时不含隔离单测。原始等长测试之外，另做[混合长度补测](ragged34.py)，在一个批次中容纳长短不同的提示。右填充后只读取有效位置，按会话保存旋转位置和有效缓存掩码，完成请求逐个退出。所有计时答案都要单独判分。该补测在训练中途增加，未用于选择模型。

## 本地推理

[推理包](https://github.com/xingzihai/LateBind/releases/download/coder-v3.4-research/LateBind-Coder-V34-inference.zip)含两份终点权重、词表、清单和最小推理代码。解压后在包根目录运行，或者直接在完整工作区执行。默认使用 CPU，需要 Linux 和 PyTorch。`--symbolic` 展示形参位置引用，脚本打印预测结构、实际代码与解析结构，不执行生成结果。

```bash
python3 LateBind-Coder-V3/generate34.py \
  "Please produce a list in input order. Look through values for numbers no smaller than 23 and not multiples of 2. For each match, add 10 to each." \
  --sig "def solve(values):" --symbolic
```

[原始运行记录](../research/V3.4/raw/v34-100m/)按文件归档。推理包和联合断点见[下载表](../research/V3.4/DOWNLOADS.md)。
