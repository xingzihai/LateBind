# V3.2 的 Python 短函数训练数据

> 这是并行调研时的候选清单。随后已采用 OpenCoder 教育分片，完成筛选与隔离复测，见 [数据记录与复现](REPRODUCE32.md)。

**首选 OpenCoder 的教学子集。** 它将题面、入口名、参考代码和断言分列，适合转成现有的 `task / sig / body`。建议用等量的新增 OpenCodeInstruct 监督 token 做对照，检验换来源能否提高泛化。[V2 只处理过第 0 片](../LateBind-Coder-V2/README.md#来源和重建)，可从[第 1 片](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/tree/main/data)起筛选，沿用 [CC BY 4.0 署名](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/blob/main/README.md)。

下列行数来自上游数据卡。本次只核对公开资料，未下载语料、执行样本或读取项目盲测。实际可用题数和跨库重复率待测。

| 优先级与来源 | 上游划分和许可 | 纳入条件与泄漏风险 |
| --- | --- | --- |
| 首选 [OpenCoder Stage 2](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2/blob/main/README.md) | `educational_instruct/train` 118,278 行，MIT | 取 `instruction`、`entry_point`、`code`、`testcase`。跳过依赖外部对象或初始化脚本的题。[论文 §4.4](https://arxiv.org/html/2411.04905v1#S4.SS4)报告按入口名和连续 10 个词元过滤 HumanEval、MBPP 等测试集，改写和改名仍可能漏过。 |
| 补充 [BigCode StarCoder2-Instruct](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) | `train` 50,661 行，[ODC-By](https://opendatacommons.org/licenses/by/1-0/) 规定数据库署名，单条内容权利另核 | 取 `instruction`，从已执行验证的 `response` 中提取单函数。无独立测试列，仅保留能抽取并复验断言的题。跳过生成用的 `prompt` 和 `seed`。[生成流程](https://github.com/bigcode-project/selfcodealign/blob/main/README-SC2INST.md)将基准去重列为可选步骤。 |
| 条件补充 [TACO](https://huggingface.co/datasets/BAAI/TACO/blob/main/README.md) | `train` 25,443 行，`test` 1,000 行留出。汇编标注 Apache-2.0，部分上游另有 MIT、CC BY 4.0 等条款 | 只考虑来源明确的 `EASY` 函数题，要求 `solutions` 非空且 `input_output` 含 `fn_name` 和输入输出对。排除标准输入输出题及授权不明的 HackerRank 来源。与 APPS、CodeContests 有共同来源，按原题 URL 合并多解。 |
| 限非商业研究 [KodCode-V1](https://huggingface.co/datasets/KodCode/KodCode-V1/blob/main/README.md) | `train` 484,097 行，CC BY-NC 4.0。默认单独存放，排除 `use_with_caution` 的 3,335 行 | 优先 Prefill 简单题中的 Instruct 样式，取 `question / solution / test`。解答和 pytest 测试来自同一模型，需独立复核边界条件。`benchmark_similarity` 只覆盖四个公共基准。 |

**仅作评测或保留。** [HumanEval](https://huggingface.co/datasets/openai/openai_humaneval/blob/main/README.md) 为 MIT，仅有 164 道 `test` 题。[MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp/blob/main/README.md) 为 CC BY 4.0，沿用已有训练题，排除 `validation / prompt / test` 及它们的清洗版、改写版。题目公开和许可宽松都不能消除训练泄漏。

## 入选前检查

1. 固定上游版本、分片、行号和许可。按原题、规范化题面和改名后的 AST 跨库聚类，同题多解留在同组。用隔离评测端提供的排重结果剔除与留出集冲突的整组，训练端不打开盲测。未排查的重叠标为未知。
2. 保留无外部依赖、可确定复验的单函数。沿用 [V2 词表](../LateBind-Coder-V2/dataset.py)和 [R1 长度检查](prepare_r1.py)，整条最多 320 token，函数体含结束符最多 128 token，超长跳过。测试仅作验收，不拼入训练提示。
3. 仅在禁网、限时、限内存的隔离环境复验规范化后的参考解。优先选能用合法边界输入区分参数互换、阈值偏移等错误的题。按来源记录通过数、独立题数、监督 token 和拒收原因。
