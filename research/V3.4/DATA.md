# 数据溯源、口径和重算

[完整报告第三节](REPORT.md)列出每次筛选、题数、重复采样和盲测污染审计。[证据目录](raw/)保留可公开的原件或摘录。历史记录中机器绝对路径在必要时替换为 `<project>`，不改模型代码、评分与计数。保留旧文件内的工作区路径、原始哈希及历史配置供对照。原运行目录的校验清单可能引用未再分发的大文件。本次分发以 [SHA256SUMS](SHA256SUMS) 和 [Release 清单](RELEASE_SHA256SUMS)为准。

## 数据从哪里来

训练语料跨代继承。请从左到右按版本构建，勿把同一来源的候选、保留、改写与重采样数相加当独立题。平台标注只说明所选上游版本的声明。原作者及其权利保留，访问外部语料时核对对应修订的适用条件。

| 来源和归属 | 在本项目中的加工 | 复核入口 |
|---|---|---|
| [NVIDIA OpenCodeInstruct](https://huggingface.co/datasets/nvidia/OpenCodeInstruct) 与 [Google Research MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp)，CC BY 4.0 | V2 既有筛选、函数化、单测和变体，沿用原署名 | [V2](../../LateBind-Coder-V2/README.md)与[既有输入包](../../LateBind-Coder-V2/inputs.zip) |
| 项目自编 R1 规则 | 16,672 个基础训练行，追加 33,344 与 50,016 条表达，合计 100,032 条，共用 4,168 个底题 | [原文](raw/augmentations/) · [规则](../../LateBind-Coder-V3/tasks.py) · [R1 测试](raw/r1-v1/) |
| 项目自编其他练习 | V3.2 配对及步长 8,752，V3.3 组合 720，V3.4 另有 973 | [exercises](raw/v32-100m/data/exercises.jsonl) · [parts](raw/v33-100m/data/parts.jsonl) · [compose](raw/v34-100m/compose.jsonl) |
| [OpenCoder educational_instruct](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2)，MIT | 两轮独立筛选，解析、裁长和隔离执行 | [首批 ID](../../LateBind-Coder-V3/results-v32/educational-ids.txt) · [V3.2 重建](../../LateBind-Coder-V3/REPRODUCE32.md) |
| [SPP](https://huggingface.co/datasets/wuyetao/spp)，CC BY 4.0 · [BigCode](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k)，数据库 ODC-By · [BertilBraun TinyPython](https://huggingface.co/datasets/BertilBraun/TinyPython)，Apache-2.0 | 提取短函数与测试或按规格补测，执行过滤。数据库许可不能替每段代码授权 | [V3.3 ID](../../LateBind-Coder-V3/results-v33/external-ids.jsonl) · [V3.3 重建](../../LateBind-Coder-V3/REPRODUCE33.md) |
| [TIGER-Lab AceCode-87K](https://huggingface.co/datasets/TIGER-Lab/AceCode-87K)，MIT 与第二轮 OpenCoder | 首分片、候选一致性审查及隔离测试 | [V3.4 ID](../../LateBind-Coder-V3/results-v34/external-ids.jsonl) · [Ace 来源](../../LateBind-Coder-V3/results-v34/ace-provenance.jsonl) · [V3.4 重建](../../LateBind-Coder-V3/REPRODUCE34.md) |

外部下载分片的文件名、字节数和 SHA-256 在 [external_sources.json](configs/external_sources.json)。按上表版本说明取得固定修订并复算。若数据服务或审查通过集有变化，先比对每条 ID 和打包摘要，记录差异，不把变化后的运行认作原轨迹。训练时只按协议提供提示和输入。盲测题目前均已公开，未来只能用于回归。[H1](../../LateBind-Coder-V3/h1/) · [H2](../../LateBind-Coder-V3/h2/) · [H3](../../LateBind-Coder-V3/h3/) · [H3 重叠](raw/v34-100m/overlap.json)。

## 机器表如何关联

所有路径相对本目录，CSV 文件为 UTF-8，首行为字段名。`experiment` 是主键，`version` 为字符串。`device` 指训练设备，`eval_device` 指评测设备。历史记录缺字段时保持空值。`budget_tokens` 是计划非填充输入，`seen` 和 `checkpoint_tokens` 为实际进度。`raw`、`source` 或样例中的 `suite_file` 连接原件。训练表的 `source` 特指抽样源。

| 资料 | 单位与统计对象 |
|---|---|
| [experiment_summary.json](metrics/experiment_summary.json) · [training_runs.json](configs/training_runs.json) · [architecture_configs.json](configs/architecture_configs.json) | 24 条主运行和重放配置。首末各至多 100 条日志均值见 window_mean。恢复段只对记录区间统计来源。控制臂和监督版必须按目标解释 |
| [training_metrics.csv](metrics/training_metrics.csv) | 133,727 条逐步记录，step、累计 seen、累计 answers、学习率、批内 nonpad/padded、秒及各臂损失。V3.4 的 late 计入加权计划损失。重复轨迹不可相加为训练预算 |
| [validation.csv](metrics/validation.csv) | 70 行有原始记录的验证点。按监督 token 计的自然对数损失。后续仅有功能快照处不补造 CE |
| [sampling.csv](metrics/sampling.csv) | 按实验与来源统计抽取次数、覆盖索引与重复数。多行可来自同一题，采样均值含未抽到的行 |
| [evaluation_metrics.csv](metrics/evaluation_metrics.csv) | 2,171 行，含终点、快照、旧版补测、干预等，整题、EOS、可解析、用例通过和成对结果分列。百分比 0–100，差值 pp。L 行附两版共同和独胜计数、双侧精确 McNemar 与可用的簇区间。ALL、细分和多措辞联合组重叠，不可直接求和 |
| [ablation_results.csv](metrics/ablation_results.csv) | 282 行，reference 与 other 指定比较方向。重训臂与测试时关槽分别解释 |
| [inference_benchmarks.csv](metrics/inference_benchmarks.csv) | 274 行，token/s、请求/s、正确请求/s，延迟 ms，缓存 KiB，峰值 MiB。相同输入、批量、设备、生成模式下再比较。空白表示未测或缺失 |
| [theory.csv](metrics/theory.csv) | 主要稠密前向乘加数，推导值，排除 GPU 吞吐推断 |
| [generation_samples.jsonl](samples/generation_samples.jsonl) | 18 对，包含真实程序、参考、测试和失败。以版本、组、题 ID 联合定位。代码均视为不可信输入 |

## 最小二次分析路径

在干净的仓库根目录使用 Python 3.12。下面前三项仅处理文件，按需在单独工作副本执行。第四项依赖 Matplotlib、Noto Sans CJK 字体。数据图重新渲染可能受库版本影响。

```bash
python3 research/V3.4/tools/analyze.py
python3 research/V3.4/tools/cost.py
python3 research/V3.4/tools/tables.py
python3 research/V3.4/tools/figures.py
```

以 V3.4 为例，按 [novel34](raw/v34-100m/novel34.jsonl) 的 ID 与措辞对齐 [长训终点](raw/v34-100m/scores/long-novel34.jsonl)。先按 `ok` 重算整题，再汇总 `passed` 和 `cases`。严格判断见 [grade.py](../../LateBind-Coder-V3/grade.py)。`snapshot`、`prior` 和关槽等记录按生成设备分开。V2 的预测与参考分别见 [observed](raw/v2-audit/observed/) 和 [suite](raw/v2-audit/suite.jsonl)。

原文样例仅在具备隔离运行条件的 Linux 主机复核。使用项目已验证的 Python 3.12.3 与 Bubblewrap。不得绕开隔离直接运行模型生成代码。已存的单测结果可直接离线阅读。

```bash
python3 -I -S -c 'import runpy;runpy.run_path("research/V3.4/tools/samples.py",run_name="__main__")'
```

[collect.py](tools/collect.py)、[originals.py](tools/originals.py)、[sampling.py](tools/sampling.py) 是从完整本地实验区提取证据及复演采样的脚本。它们要求原 `runs/` 和上游处理产物，不能只凭 Git 工作树重新导出。导出后即可用 [analyze.py](tools/analyze.py) 独立复算。
