# V3.4 的英文短函数与同题改写

本次从已有的 99,904 条 TinyPython 记录中提取了 **2,842 条待复验候选，附 36,758 个输入输出用例**。覆盖 50 个操作标签、351 种输入类型与操作、条件的组合。计数发生在隔离执行之前，不能当作通过数或独立算法数。其他分片和下列两个改写语料均未混入本次候选。

| 输入 | 候选数 | 代表操作 |
| --- | ---: | --- |
| 字符串列表 | 1,106 | 按前后缀筛选、最长和最短匹配、词频、分组 |
| 字符串到整数的字典 | 689 | 按键或值筛选、排序、反向分组、找极值对应的键 |
| 字符串 | 588 | 字符频次、相邻去重、按位置过滤 |
| 两个整数列表 | 243 | 对应位置的和、积与差、交错合并、保序去重 |
| 整数列表 | 216 | 闭区间内外的计数、聚合、查找、分组 |

## 生成与验收

在仓库根目录运行 `python -B LateBind-Coder-V3/variants34.py`。已有候选文件时脚本拒绝覆盖。[提取脚本](variants34.py)使用 [V3.3 的部分输入和基础谓词](tiny33.py)，根据 `seed.input_kind / operation / condition` 独立计算预期输出。用例包含空输入、重复值、并列极值、相等边界、负数、大小写、空白符和不等长列表。原始代码只做静态解析，测试由本项目生成。

- 用规范化题面和变量改名后的语法树排除历史训练重复项，按已使用的测试结构拦截冲突。排除 V3.3 已有 TinyPython 种子，每个规格最多十条。候选内 `id`、`origin`、规范化题面和结构各有 2,842 个唯一值。结构去重无法证明语义完全不同。
- 复用 [V3.2 解析检查](curate32.py)，函数体必须能按原词表往返编码，整条最多 320 token，监督部分最多 128 token。每条记录保留 `id/group/sig/body/task/tests/origin/spec`，其中 `group=tiny34`，`id` 后缀为从零开始的源文件行号。
- 原始英文描述和程序有时偏离生成种子。待隔离执行所有用例后，只接收全部通过的函数。对相等边界、空结果和并列处理仍有歧义的描述应另行核对。测试仅用于验收。

候选写入 `runs/v34-extra/tiny-candidates.jsonl`，SHA-256 为 `ef24c10671966011c9161782c364013cad9a04cb727d75d3368c7d4de525caad`。

## TinyPython 上游

[Bertil Braun 的数据卡](https://huggingface.co/datasets/BertilBraun/TinyPython/blob/main/README.md)标注 Apache-2.0，按[仓库提交](https://huggingface.co/datasets/BertilBraun/TinyPython/commit/1b1ecba91d931ffe5d97d22300ea370499432d3b)固定到 `1b1ecba91d931ffe5d97d22300ea370499432d3b`。英文需求取 `task_description`，带注解的整函数取 `code`，种子另有 `description_style`、`naming_style`、`edge_behavior` 和 `seed_id`。上游生成时排除了测试，仅检查结构。以下四个文件同属 `train`，在[文件目录](https://huggingface.co/datasets/BertilBraun/TinyPython/tree/main/data)核对了文件名与标称大小。

| 固定修订文件 | 大小 | 用途 |
| --- | ---: | --- |
| [qwen25_coder_7b_small.jsonl](https://huggingface.co/datasets/BertilBraun/TinyPython/resolve/1b1ecba91d931ffe5d97d22300ea370499432d3b/data/qwen25_coder_7b_small.jsonl) | 134 MB | 已有本地 `runs/v33-100m/tiny.jsonl`。实算 SHA-256 与[上游文件页](https://huggingface.co/datasets/BertilBraun/TinyPython/blob/main/data/qwen25_coder_7b_small.jsonl)一致，值为 `7793c3288a95d128614dff8bdfcfecc431ffffe245a7a8f51331ac0bedb46e80` |
| [phi4_mini_small.jsonl](https://huggingface.co/datasets/BertilBraun/TinyPython/resolve/1b1ecba91d931ffe5d97d22300ea370499432d3b/data/phi4_mini_small.jsonl) | 133 MB | 下一批优先核对另一生成模型的英文表达 |
| [qwen25_coder_7b_big.jsonl](https://huggingface.co/datasets/BertilBraun/TinyPython/resolve/1b1ecba91d931ffe5d97d22300ea370499432d3b/data/qwen25_coder_7b_big.jsonl) | 1.79 GB | 扩展长尾操作组合 |
| [phi4_mini_big.jsonl](https://huggingface.co/datasets/BertilBraun/TinyPython/resolve/1b1ecba91d931ffe5d97d22300ea370499432d3b/data/phi4_mini_big.jsonl) | 1.74 GB | 交叉核对不同措辞和实现 |

后三片未下载，文件 SHA-256 未核实。跨片时应使用文件名和行号定位，按规格及独立用例重新配对，不能仅凭相同 `seed_id` 判定同题。

## 两个可补充的表达来源

1. **英文同题改写**。[CoNaLa](https://huggingface.co/datasets/neulab/conala/blob/main/README.md) 的 `curated/train` 有 2,379 条，保留 500 条测试题。按 `question_id` 分组，`intent` 是原始 Stack Overflow 问题标题，`rewritten_intent` 是人工澄清后的请求，`snippet` 为代码片段。先核对是否新增约束，再配对到已有可复验的短函数。数据卡标注 MIT，原帖还要按[发布时适用的 CC BY-SA 条款](https://stackoverflow.com/help/licensing)核对署名和共享要求。
2. **同题跨语言对齐**。[mAPPS-filtered](https://huggingface.co/datasets/deokhk/mapps-filtered) 标注 Apache-2.0，将 974 道 APPS 入门题的英文题面译为西班牙语、韩语、中文、孟加拉语、泰卢固语和斯瓦希里语。用 `problem_id` 与 `url` 对齐 `question`、`solutions`、`input_output`。它按语言划分，题目采用标准输入输出，训练来源和上游授权需与 [APPS](https://huggingface.co/datasets/codeparrot/apps/blob/main/README.md) 逐题核对。当前只建议用来研究翻译后是否改变边界条件，避免误将测试题译文放入训练。
