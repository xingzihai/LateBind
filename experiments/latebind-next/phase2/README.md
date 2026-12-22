# LateBind-Next 7M Phase II

2026-12-22 · [中文研究报告](RESULTS.md) · [逐种子结果](SEEDS.md) · [复现和检查点恢复](BACKENDS.md) · [第一阶段](../modern/RESULTS.md)

本目录是一条独立中文研究路线。33 组地址实验与 15 组统一输出实验均为 7,082,240 参数。位置捷径可以复现，双人物反事实暴露了原始模型的绑定失败。联合复制能生成部分非连续答案，内部确认尚落后于纯抽取。8 槽写入的效果取决于干扰位置和遗忘速度。这里的模型仍不适合直接用于开放问答。

## 从研究问题查找证据

|问题|设计与实现|结果|
|---|---|---|
|位置复制能解释多少|[计划](PLAN.md)、[众数基线](shortcuts.py)、[成对构造](design.py)|[全部干预](DIAGNOSTICS.md)、[复核](reports/audit.json)|
|读到下一字的影响|[可切换地址](address.py)、[矩阵](panel.py)|[逐种子](SEEDS.md)、[位移](reports/offset.csv)、[初始化与顺序](reports/other.csv)|
|问谁能否改变答案|[四问实验](BINDING.md)、[局部线索](CLAUSES.md)|[冻结校正](reports/binding-ablation.csv)、[独立指针](reports/clauses.json)|
|生成和复制如何共存|[协议](PROTOCOL.md)、[确认登记](CONFIRM.md)、[公式](MATH.md)、[训练](mixture.py)、[解码](inference.py)|[配对差异](reports/paired.json)、[实际输出](reports/examples.json)|
|活跃状态是否有界|[写入实现](slots.py)、[迟到初值](late_state.py)|[容量、时延与干扰](MEMORY.md)、[预填和增量](reports/bench.json)|
|语料和训练成本|[生成器](composition.py)、[数据包](packet.py)、[PyTorch](torch_train.py)|[混合清单](reports/composition.json)、[隔离材料](reports/ocnli.json)、[训练记录](reports/mix-training.json)|

## 交付和复验

命令均从 experiments/latebind-next 执行。权重、优化器、词表和合成输入分开交付，见[文件校验和](SHA256SUMS)。原始语料与样本级运行日志不放入 Git。直接推理可只解压 Mix 或 Address 包，使用其中的词表。Replica 对应 read 追加种子，Offsets 对应不同地址时机，Order 对应额外初始化与批次顺序。Resume 仅包含四个 read 试跑的最终优化器。Data 包不含第三方原文。

按 [BACKENDS.md](BACKENDS.md) 依次构建和复验，再运行以下命令生成探索性表格。确认分数已经公开，不可再将这些题作为盲测。

```sh
python phase2/examples_qa.py
python phase2/distance.py
python phase2/distance.py --decay
python phase2/distance.py --places
python phase2/memory_table.py
```
