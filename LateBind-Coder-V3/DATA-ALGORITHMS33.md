# V3.3 新增 Python 算法数据候选

**独立验证优先用 ExeDec 的 DeepCoder 训练生成器。** 它先用专用语言解释器算出预期结果，再把程序转成短 Python 函数，可检验相同操作在两种实现下的结果。需要现成英文题面时，优先选 Exercism 中能排除基准重合的题目。需要扩大题面覆盖时，再筛 NVIDIA 的英文合成题。

以下仅核对公开文件页、文档和生成器源码。规模为筛选前数据，未下载、运行或统计短函数保留率。

## 1. ExeDec / DeepCoder，训练组合算法

- [官方说明与许可](https://github.com/google-deepmind/exedec#generating-new-data)将软件列为 Apache-2.0，其他材料列为 CC BY 4.0。只取[生成器](https://github.com/google-deepmind/exedec/blob/main/tasks/deepcoder/dataset/write_data.py)的 `split=train` 整程序记录，字段为 `program`、`inputs`、`outputs`。仓库现成的 JSONL 是测试和少样本示例，全部排除。
- [Python 转换逻辑](https://github.com/google-deepmind/exedec/blob/main/tasks/deepcoder/deepcoder_dsl.py#L503-L538)提供 `to_python_program(version=4)`。先组合排序、过滤、计数、切片和求和。排除仍依赖外部模块的 `Scanl1` 及[越界语义有差异的 Access](https://github.com/google-deepmind/exedec/blob/main/tasks/deepcoder/deepcoder_dsl.py#L399-L401)。英文题面需自写，按操作树分组，另采未写入题面的合法输入复验。

## 2. Exercism Python，人工题面与独立预期值

- [Python 练习库](https://github.com/exercism/python/tree/main/exercises/practice)和[跨语言规范库](https://github.com/exercism/problem-specifications)均采用 MIT。保留两边的版权与许可声明。无官方训练划分。[Aider 基准](https://aider.chat/docs/leaderboards/)使用了 Exercism，无法排除评测重合的题族暂缓纳入。
- 以二分查找为例，[英文题面](https://raw.githubusercontent.com/exercism/python/main/exercises/practice/binary-search/.docs/instructions.md)、[12 行参考函数](https://raw.githubusercontent.com/exercism/python/main/exercises/practice/binary-search/.meta/example.py)和 [11 项 Python 测试](https://raw.githubusercontent.com/exercism/python/main/exercises/practice/binary-search/binary_search_test.py)分开存放。测试源自[独立维护的规范数据](https://raw.githubusercontent.com/exercism/problem-specifications/main/exercises/binary-search/canonical-data.json)。按练习名对齐文件，核对异常约定。

## 3. NVIDIA OpenCodeInstruct，扩大英文题面覆盖

- [官方数据卡](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/blob/main/README.md)标注 CC BY 4.0，允许模型训练。保留署名、原始 ID 与改动记录。`train` 共 500 万条，含通用和算法题，[共 50 片](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/tree/main/data)，可先抽查 [133 MB 首片](https://huggingface.co/datasets/nvidia/OpenCodeInstruct/resolve/main/data/train-00000-of-00050.parquet)。
- 先筛 `domain=algorithmic`，将 `average_test_score` 转成数值后取 1。解析 `unit_tests`、`tests_execution_status`，要求非空、等长且全部通过。用 `input` 作题面，从 `output` 提取单一函数。[论文 §2](https://arxiv.org/html/2504.04030v1)说明算法题沿用 TACO 种子，同一模型基于题解生成断言。与旧库跨来源去重，另补独立边界测试。

## 4. CodeI/O Raw，补充真实代码的输入输出

- [官方数据卡](https://huggingface.co/datasets/hkust-nlp/CodeIO-PyEdu-Reasoning-Raw/blob/main/README.md)发布[单一原始文件，989 MB](https://huggingface.co/datasets/hkust-nlp/CodeIO-PyEdu-Reasoning-Raw/resolve/main/0_368500_filtered_v2_ds25.sced.jsonl)，未单列训练分区。数据库采用 [ODC-BY](https://opendatacommons.org/licenses/by/1-0/)，单条代码需按 `source` 另核授权，无法追溯的记录排除。
- 组合 `problem_description` 和 `io_requirements`，用 `funcname` 定位 `refcode` 的入口。过滤 `ios` 为空、依赖多文件或题意缺失的记录。预期值来自参考代码执行，只支持结果复现。按来源和规范化函数分组，防止同一函数因输入变化进入不同划分。

所有来源统一用项目分词器量完整目标函数，保留 **< 320 token** 的样本。跨版本对题面、规范化 AST 和生成模板去重。仅使用已有公开排除指纹，盲测保持封闭。后续验证在禁网、限时、限内存的隔离环境完成。
