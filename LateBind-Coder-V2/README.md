# LateBind-Coder V2

**已完成 S4000 训练与对照评测。** [下载实验报告](s4000/LateBind-Coder-V2-Report.pdf) · [获取两份权重、原始日志和独立盲测包](s4000/README.md) · [摩尔线程训练包](s4000/LateBind-S4000-V2.zip)

下方命令针对原有 CPU / NVIDIA CUDA 版本。摩尔线程 MUSA 请使用上面的 S4000 归档。

本分支提供两套各 7,137,920 参数的 Python 代码生成模型和同数据训练脚本。使用一个 GPU 依次更新两个模型。项目不会连到云控制台、创建实例或自动关机。当前发布包已做 CPU 验证，尚无实机 CUDA 测量。

## 在 AutoDL 跑一轮

使用单卡 CUDA 版 PyTorch，推荐 Python 3.12 与 PyTorch 2.6。打开 JupyterLab 的终端，在新目录获取本分支。

```bash
cd /root/autodl-tmp
git clone --branch coder-v2 --depth 1 --filter=blob:none --sparse https://github.com/xingzihai/LateBind.git latebind-v2
cd latebind-v2
git sparse-checkout set LateBind-Coder-V2
cd LateBind-Coder-V2
bash gpu.sh bench
```

已解压本项目训练包的用户直接在含 gpu.sh 的目录执行最后一条即可。脚本会报告 GPU、PyTorch、CUDA 和 BF16 支持，校验数据并对两个模型预热和计时。缺少 CUDA 就退出。结束后将 bench-cuda-日期时间/summary.json 载入 compare.html 比较时长。短测用的权重会丢弃。

确认时间和预算后，在同一目录启动每版 5,000 万输入 token 的独立实验。每次运行使用新建的 gpu50m 目录，按相同随机种子从头训练以应用完整学习率计划，完成后自动评测。

```bash
bash gpu.sh train
```

- 训练中断且已有 gpu50m/pair.pt 时执行 `bash gpu.sh resume`。训练结束仅需重新评测时执行 `bash gpu.sh score`。
- 从另一个终端查看 gpu50m/steps.jsonl 最后一行，seen 为每版已处理的非填充输入数。没有网络回传。
- 备份 gpu50m/results-日期时间.zip。这是分析用的结果包。另存 gpu50m/late.pt、gpu50m/transformer.pt 作为推理权重，需要续训时也保留 gpu50m/pair.pt。完成备份后在控制台关机。脚本结束并不代表停止计费。
- 每 250 步保存两套优化器和权重的联合检查点。数据盘请留足空间。运行中不要更新代码、同时写入相同目录或提交本地权重。
- 所有训练和测试输入都在 inputs.zip。start.sh 和 score.sh 会运行 prepare.py 检查并展开文件。单独使用 check.py 或 infer.py 前应先执行 `python prepare.py`。
- 本次大规模实验使用与小规模试验相同的数据，5,000 万 token 包括重复抽样。正式结果应单独比较外部题和改写题，并结合各自的用例覆盖率解读。

## 先比较算力

用浏览器打开 compare.html。已有 CPU 基准可以直接查看。要复现它，请在解压后的项目目录中运行 `bash start.sh cpu`。验证参数量、因果性、最长 2,048 位置的缓存与并行计算一致性可运行 `python check.py`。

需要测试 GPU 时，通过 AutoDL 的 JupyterLab 上传压缩包，解压并在终端进入项目目录。运行以下命令。

```bash
bash start.sh cuda
```

默认只校准。缺少 CUDA 会退出。CPU 默认 FP32。GPU 在支持时对适合的算子使用 BF16，其他情况使用 FP32。要单独控制精度，可运行 `python train.py bench --device cuda --precision fp32 --out gpu_fp32`。短测结束后，在本地 compare.html 载入 bench-cuda-日期时间/summary.json，对照估算时间。完成后请检查实例状态，命令结束不会关闭计费中的机器。

两模型轮换先后顺序，每步看到相同的数据。3 次预热后计时 16 步，每步约 2,048 个填充后位置。计时包括组批、数据转移、前向、反向和参数更新。测完丢弃权重。每版的有效输入计数除以两版合计耗时，得到配对进度。两版各 500 万 token 的合计时长等于 500 万除以这个速率。未计初始化、检查点、评测、设备争用等。2,048 是可用的最大上下文，常规训练序列上限 320，本次计时不代表整批 2,048 长序列的速度。

## 选好预算后再训练

以下是每版约 100 万输入 token 的示例。最后一个完整批次可能稍微超出预算。若用 CPU，将 cuda 换为 cpu。每次独立实验使用新目录名。

```bash
bash start.sh cuda train 1000000 run01
bash score.sh cuda run01
```

中途中断时可使用 `bash start.sh cuda resume 1000000 run01`，保持预算、随机种子、学习率、批量与数据相同。每 250 步和任务结束时统一保存两个模型与优化器到 pair.pt，预留至少 1 GB 磁盘空间。推理用 late.pt 和 transformer.pt。以给定英文任务和函数签名试生成可执行 `python infer.py --weights run01`。评测压缩包保存原始输出和统计，不含模型。CPU 与 GPU 的浮点路径不同，无法保证逐字相同。训练过程中不要使用最终测试题选模型。初步检查泛化可在测试前运行 `python evaluate.py --dev --weights run01 --out dev01`。

## 实验设计

- 相同词表、同一批次顺序、优化器、学习率曲线和目标。两版均移除绝对位置表，改为 RoPE。词表含 2,444 个单元，保留 UTF-8 字节回退。隐藏维度 320、五层、五头、前馈维度 1,344。Transformer 使用全因果注意力。LateBind 有两层局部注意力和三层门控递归。它把提示摘要与签名附近五个位置一起留到末层读取。
- 数据总计 63,357 条改写后的训练记录，共 4,239,728 个非填充输入单元。多种写法共享参考答案。每八步，四步取 OpenCodeInstruct，一步取 MBPP 训练题，三步取组合练习。训练只对函数体和结束标识计算损失。有放回抽样。较大的预算意味着多轮复用，建议先测小预算，继续扩大数据多样性再决定是否上 5,000 万。
- 沿用 V1 的 204 道留出组合题、126 道外部短题、78 道开发题。评测保留原文、同义改写、追加空格、去句号和关闭记忆对照。相同的原始测试用例和 6,528 个额外输入。由于新分词器不同，函数体生成上限改为 128 单元，V1 为 72。训练数据、词表和结构一起改变，版本差距不能单独归因于其中一项。不要将子集与完整 MBPP 排行比较。
- 已检查训练和测试的题面无完全重复，并排除标识符归一化后与留出答案 AST 相同的训练样本。相似题意、相近算法和共同模板仍可能重叠。用例通过不能保证所有输入正确。执行器用受限语法、子进程和资源限制，仅用于此项目，不可作为执行外来任意代码的隔离系统。

## 来源和重建

1. 训练种子、开发集和测试集沿用 LateBind-Coder V1 的受控练习和 [Google Research MBPP](https://github.com/google-research/google-research/tree/master/mbpp)，Austin 等，2021，见 source.md 和[数据卡](https://huggingface.co/datasets/google-research-datasets/mbpp)，CC BY 4.0。规范化函数名、签名和代码排版，保留训练分区中的 156 题。
2. 新增题目是 [NVIDIA OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) 的筛选派生数据，Ahmad 等，2025，CC BY 4.0。取 data/train-00000-of-00050.parquet 共 100,000 条。按上游测试分数、单函数、语法、可解析断言和相似度筛选。4,706 道通过本地 46,553 个用例，其中 4,553 道至少有一种写法进入训练。规范化名称、提取简短需求和文档描述，去除类型注解，变化标点和上下文。该分片是合成数据，不等同于 10 万道人类编写的独立真题。
3. 许可全文见 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)。训练与测试不需要联网。发布包只包含最终使用的输入和词表，省略原始候选数据。随包 data.sha256 固定四份输入。
