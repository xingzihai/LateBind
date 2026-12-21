# V3.4 短算法与组合泛化

**先用 AceCode 首片。** [官方 train](https://huggingface.co/datasets/TIGER-Lab/AceCode-87K/blob/main/README.md) 标 MIT，共 87,149 题、[11 个分片](https://huggingface.co/datasets/TIGER-Lab/AceCode-87K/tree/main/data)。本轮仅下载[首片 92.2 MB](https://huggingface.co/datasets/TIGER-Lab/AceCode-87K/resolve/main/data/train-00000-of-00011.parquet)，实际 SHA-256 与[发布页](https://huggingface.co/datasets/TIGER-Lab/AceCode-87K/blob/main/data/train-00000-of-00011.parquet)一致。

- 首片 7,923 题均为 `oss`。从 `inferences` 选上游 `pass_rate=1` 的实现，优先选择多个模型给出相同规范化代码的解。将 `question`、函数和 `test_cases` 交给项目 `curate32.parse` 静态转换。
- [ace34.py](ace34.py) 输出 1,051 道候选（本地 `runs/v34-ace/candidates.jsonl`，按本页脚本重建），共 19,936 个字面测试，每题至少 3 个不同输入。760 题有跨模型同实现共识。详见[逐题来源](../research/V3.4/raw/v34-ace/provenance.jsonl)和[校验记录](../research/V3.4/raw/v34-ace/manifest.json)。未执行候选代码或断言，数量为隔离判分和跨库去重前统计。
- [上游论文](https://arxiv.org/html/2502.01718v1)说明题面基于 Magicoder 和 Stack Python 改写，测试经生成模型筛选。模型共识不能保证题意正确。建议另补空输入、重复值和相反顺序的用例，按来源、题面及规范化 AST 跨版本去重。

## 补充训练数据

| 官方说明和文件 | 可用内容与限制 |
|---|---|
| [NVIDIA Unconditional Algorithmic](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1.1/blob/main/README.md) · [train 单片 208 MB](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1.1/resolve/main/Nemotron-Pretraining-Unconditional-Algorithmic/part_000000.parquet) | CC BY 4.0。用 `uuid` 留源，从 `text` 抽取独立函数。格式多样，无统一测试，需补独立验证。避开同仓的 Code Concepts，作者说明其[概念取自 HumanEval](https://huggingface.co/blog/nvidia/synthetic-code-concepts)。 |
| [Open-R1 Codeforces](https://huggingface.co/datasets/open-r1/codeforces/blob/main/README.md) · [verifiable 训练小片 26.3 MB](https://huggingface.co/datasets/open-r1/codeforces/resolve/main/verifiable/train-00007-of-00010.parquet) | 训练分区 8,338 题，`id`、`description`、`official_tests`、`official_tests_complete`。可独立验算标准输入输出转换。仅限单解题，并与 TACO、APPS、CodeContests 按题号去重。元数据标 CC BY 4.0，正文写 ODC-By，授权冲突解决前暂缓。 |
| [Open-R1 Verifiable Python](https://huggingface.co/datasets/open-r1/verifiable-coding-problems-python_decontaminated-tested/blob/main/README.md) · [train 首片 34.8 MB](https://huggingface.co/datasets/open-r1/verifiable-coding-problems-python_decontaminated-tested/resolve/main/data/train-00000-of-00003.parquet) | 15,068 条。可筛 `gold_standard_solution` 非空、`verification_info.test_cases` 含 `fn_name` 且 `test_reward` 满分的题。数据卡未标许可，也未详述去污染过程。需按 `source` 和 `in_source_id` 核准来源与训练归属，暂缓。 |

## 可独立验算的短函数素材

下列代码库均为 MIT，保留相应版权和许可。上游没有训练分区，宜先排除评测衍生题，再将同题实现与组合变体归为一组。只需读取静态源码。

- [keon/algorithms](https://raw.githubusercontent.com/keon/algorithms/master/LICENSE) 的 [delete_nth](https://raw.githubusercontent.com/keon/algorithms/master/algorithms/arrays/delete_nth.py) 有朴素和计数两版，配有[独立测试文件](https://raw.githubusercontent.com/keon/algorithms/master/tests/test_array.py)。适合组合限频、保序和分组。
- [more-itertools](https://raw.githubusercontent.com/more-itertools/more-itertools/master/LICENSE) 的[函数文件](https://raw.githubusercontent.com/more-itertools/more-itertools/master/more_itertools/more.py)和[测试文件](https://raw.githubusercontent.com/more-itertools/more-itertools/master/tests/test_more.py)可按函数名对齐。优先用 `consecutive_groups`，将每组转成列表再比较，补负数、断点与重复元素。
- [TheAlgorithms/Python](https://raw.githubusercontent.com/TheAlgorithms/Python/master/LICENSE.md) 的[最大连续子数组和](https://raw.githubusercontent.com/TheAlgorithms/Python/master/dynamic_programming/max_subarray_sum.py)含 9 个 doctest。可用小规模区间枚举独立验算，分开处理允许空子数组和禁止空子数组的题意。
