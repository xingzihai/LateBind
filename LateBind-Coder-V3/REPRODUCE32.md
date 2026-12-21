# 复现 V3.2

[训练与评测结果](V32.md) · [冻结协议](protocol32.json) · [Python 语料调研](DATA-PYTHON.md) · [算法语料调研](DATA-ALGORITHMS.md) · [原始数据来源](../LateBind-Coder-V2/README.md)

## 模型和表示

使用 V3.0 的 LateBind 九槽骨干与全因果 Transformer，不使用 V3.1 的均值形参槽。词表尺寸 2,444，两个模型各有 7,137,920 个可训练参数。输入、答案标签和损失掩码逐批共享。V3.2 的改动是两者共用的签名位置引用、训练语料和训练配置。这个实验不能将进步全部归因于 LateBind 结构。

[binding32.py](binding32.py) 解析最多五个普通位置参数。原 UTF-8 字节回退中，不可能由合法 UTF-8 编码产生的字节 F5 至 FE 对应 ID 250 至 259。用它们表示五个形参位置，每个位置分别有带一个前导空格和无空格两种形式。编码题面、签名和训练目标时只替换与参数名完全相同的词元。生成时模型预测引用的位置，解码器按当前请求的签名展开。没有输出重命名、自动修复和重试。越界引用保留为不可执行标记。旧版 V2 默认解码器不兼容该词表语义。

同构改名往往被编码为完全相同的序列，单参复制的主要收益由这种表示带来。位置选择、次数和函数体仍由模型决定。名称表需要在每个请求上保留，逻辑张量缓存以外另有至多五个字符串，长度随输入变化。当前词法匹配不做语义作用域分析，会把同名自然语言单词、局部变量和字符串中的匹配也编码成引用，重名和遮蔽需要单独处理。

## 训练集

原 R1 数据及其词表按哈希复用。新增项目自编的 560 条双输入配对或镜像练习与 8,192 条步长切片、映射、归约组合题，分别用独立计算函数构造测试。一共 105,024 个参考用例通过了 V2 隔离判分器。首次验证有一条自编参考解触发时间限制，复验整批时全部通过。

另取 [OpenCoder Stage 2 educational_instruct](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2/blob/main/README.md) 的 [Parquet 训练分片](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2/resolve/main/educational_instruct/train-00000-of-00001.parquet)。发布页标注 MIT，来源与方法见 [OpenCoder 论文](https://arxiv.org/abs/2411.04905)。SHA-256 为 `59cc262e240140ca265655a8d14d2a0f28139164a8e532294308692408095759`。原片 118,278 行。只读取数据字段，限制单函数和参数个数，使用 AST 解析后重建简化签名及函数体。仅接受至少三个不同的字面量输入和等值断言，从不直接运行上游断言。过滤题面、规范化 AST 和已知开发与回归集的结构冲突，限制同一结构最多三条，按来源顺序收集首批 16,000 条候选即停。候选覆盖 15,729 种规范化结构。严格隔离复测后通过 14,812 条、48,784 个用例，剔除受限语法 1,044 条、错误 141 条、超时 3 条。保留原 seq_id。其余调研数据集未混入此次训练。

最终 103,593 条记录，含改写，不等同于独立算法题数。逐条排除末尾 EOS 后共 7,381,358 个输入、3,652,430 个监督目标。每 16 步有 4 步 OpenCodeInstruct、4 步 OpenCoder、4 步原 R1 练习池、2 步步长组合、1 步配对、1 步 MBPP 训练集。按长度桶有放回采样。训练预算采用原训练器非填充位置的计数法，短行的 EOS 也可能计入，末批完整保留。大量重复的小题族可能导致记忆，训练输入量不代表独立样本量。

## 重建与验证

在完整仓库根目录操作，先按 [R1 说明](README.md) 准备 `runs/r1-v1/`。数据处理和判分使用 Linux x86-64、Python 3.12.3、Bubblewrap，Parquet 转换单独使用 Python 3.11.17 与 DuckDB 2.0.1。训练机已有 CUDA 环境，使用 PyTorch 2.12.1+cu126，Python 3.14.4。示例使用全新目录，既有实验不可覆盖。

```bash
set -euo pipefail
V=LateBind-Coder-V3
D=runs/v32-new
mkdir -p "$D/data"
cp runs/r1-v1/candidate/vocab.json "$D/data/"
python3 "$V/prepare32.py" "$D/data"
curl -fL 'https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2/resolve/main/educational_instruct/train-00000-of-00001.parquet' -o "$D/educational.parquet"
python3.11 "$V/export32.py" "$D"
python3 "$V/curate32.py" select "$D"
python3 -I -S -c 'import sys,runpy;sys.path.insert(0,"LateBind-Coder-V3");runpy.run_path("LateBind-Coder-V3/curate32.py",run_name="__main__")' vet "$D"
python3 "$V/suite32.py" "$D"
python3 "$V/legacy32.py" "$D"
sha256sum "$D/data/manifest.json" "$D"/*32.jsonl
```

原始整包清单的摘要、开发集和计时题摘要见 [protocol32.json](protocol32.json)。外部参考解超时会影响入选清单，复现时优先使用原实验的冻结包。隔离测评要求独立网络命名空间、只读运行时、无项目文件、V2 许可语法和每例 35 ms 限制。模型答案只在该环境执行。训练机只需要 `data/{batches.jsonl,external.jsonl,manifest.json,vocab.json}`、开发及回归和计时输入文件、项目源码及原始 R1 短提示池。

## GPU 训练与本地判分

两台机器都从仓库根目录设置同名变量。示例按阶段执行。GPU 机保持同一时刻一个实验，使用 V100 SXM2 16 GB。每个种子从头开始。短训验证完再单独启动目标 1 亿的训练。只有终点用于正式比较。

```bash
V=LateBind-Coder-V3
D=runs/v32-new
# GPU 主机
bash "$V/run32.sh" "$D" test amp
bash "$V/run32.sh" "$D" seeds amp
# 同步进度、逐步日志、设置、状态和预测到本地判分机
grade32() {
  /usr/bin/python3.12 -I -S -c 'import sys;sys.path.insert(0,"LateBind-Coder-V3");import grade32;grade32.main()' "$D" "$@"
}
grade32 dev32 seed-2702 seed-2703 seed-2704
python3 "$V/gate32.py" "$D"
# GPU 主机
bash "$V/run32.sh" "$D" long amp
bash "$V/finish32.sh" "$D"
# 本地判分机，取回最新产物后运行
grade32 dev32 long
grade32 reg32 long
grade32 legacy32 long
grade32 traffic32
python3 "$V/verify32.py" "$D" seed-2702 seed-2703 seed-2704 long
```

[train32.py](train32.py) 使用共享工作区 CUDA Graphs、4,096 个填充位置、确定性数学 SDPA、FP16 自动混合精度、FP32 主权重与 AdamW、固定损失缩放 128。先反缩放再裁剪，任一非有限值会阻止配对更新。约每 1,000 步及快照点原子写断点。恢复时确认无原进程写入同一目录，保留原目录副本，再用下列相同配置恢复。

```bash
source .venv/bin/activate
python -u "$V/train32.py" --data "$D/data" --out "$D/long" --precision amp \
  --seed 2705 --tokens 100000000 --interval 10000000 --resume
```

快照诊断用 `snapshot32.sh` 和 `grade32 dev32 snapshot-实际输入数`，终点只按正式流程评测。历史结果查看 [代码对照页](results-v32/review.html)。H1 是一次性留出集，揭晓后仅用于回归。

### 归档评测和结果页

本次 H1 已在训练结束后揭晓。复核时应优先读取已存档的预测。若需要复现整个既有评测，对新目录执行下列步骤。训练机当时仅收到 `h1-prompts.jsonl`。揭晓后的 [H1 原件](h1/holdout-v1.jsonl)已归档。在新工作区执行 `mkdir -p runs/r1-blind && cp LateBind-Coder-V3/h1/* runs/r1-blind/` 可还原路径。

```bash
# 判分机先取回 long/settings.json 和 long/summary.json
python3 "$V/release32.py" "$D"
# 只将 h1-prompts.jsonl 发往同一训练主机输出目录
bash "$V/blind32.sh" "$D"
# 判分机取回 long-h1.jsonl，确保所有阶段的预测与日志都已同步
grade32 h1 long
python3 "$V/audit32.py" "$D"
python3 "$V/monitor32.py" "$D"
python3 "$V/review32.py" "$D"
```

CPU 中间快照使用 `bash "$V/snapshot32.sh" "$D" "$D"/long/snapshot-????????.pt` 生成，再对每个实际快照名运行 `grade32 dev32 snapshot-实际输入数`，最后重建结果页。加速器原版 FP32 后向计算仍为默认配置，V3.2 通过可选的 backward_fn 使用混合精度。旧 V3.1 断点的代码校验若要求旧版 graph_step.py，可从本地 `runs/v32-100m/graph_step_v31.py` 在独立的旧环境中恢复。
