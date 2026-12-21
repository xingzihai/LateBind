# Python 短函数训练数据候选

> 这是并行调研时的候选清单。随后已采用 OpenCoder 教育分片，完成筛选与隔离复测，见 [数据记录与复现](REPRODUCE32.md)。

**首选 OpenCoder 的 `educational_instruct`，再用 APPS 和 TACO 的函数题补算法覆盖。** 下表按公开数据卡和文件页核对。数量为筛选前规模，未下载或运行数据，未测量小于 320 token 的保留率。多分片数据只链接训练集首片与目录。

| 来源与训练文件 | 参考解、测试与筛选建议 | 发布许可与来源边界 |
|---|---|---|
| [OpenCoder Stage 2](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2/blob/main/README.md) · 118,278 条 · [Parquet，53.6 MB](https://huggingface.co/datasets/OpenCoder-LLM/opc-sft-stage2/resolve/main/educational_instruct/train-00000-of-00001.parquet) | 只取 `educational_instruct`。用 `instruction` 和签名作输入，`code` 作目标，按 `entry_point` 和 `testcase` 校验。作者报告执行过断言，并按评测入口名与 10-gram 去重，见[论文 §4.1、§4.4](https://arxiv.org/html/2411.04905v1)。 | 数据卡标 MIT。[种子语料](https://huggingface.co/datasets/OpenCoder-LLM/opc-annealing-corpus)来自 The Stack v2 算法代码。 |
| [APPS](https://huggingface.co/datasets/codeparrot/apps) · 5,000 题 · [JSONL，107 MB](https://huggingface.co/datasets/codeparrot/apps/resolve/main/train.jsonl) | 用 JSON 解析 `solutions` 和 `input_output`。仅少量题提供 `fn_name`，优先取有该字段且 `inputs`、`outputs` 成对的题。[原始键](https://huggingface.co/datasets/codeparrot/apps/blob/main/apps.py)为 `id`。 | 镜像标 MIT。保留原题 URL，分别核对 Codewars、AtCoder 等来源。 |
| [TACO](https://huggingface.co/datasets/BAAI/TACO) · 25,443 题 · [Arrow 首片](https://huggingface.co/datasets/BAAI/TACO/resolve/main/train/data-00000-of-00009.arrow) · [共 9 片](https://huggingface.co/datasets/BAAI/TACO/tree/main/train) | 与 APPS 共用函数题筛选逻辑。用 `skill_types`、`tags` 分层补齐排序、区间查询等题型。剔除缺参考解或缺测试的记录。 | 作者部分 Apache-2.0，另含 MIT 与 CC BY 4.0 内容。数据卡明确称 HackerRank 权利状态不明，建议排除。 |
| [SPP](https://huggingface.co/datasets/wuyetao/spp) · 约 3 万条 · [已验证 JSONL，10.4 MB](https://huggingface.co/datasets/wuyetao/spp/resolve/main/SPP_30k_verified.jsonl) | 只取 `SPP_30k_verified.jsonl`。[目录](https://huggingface.co/datasets/wuyetao/spp/tree/main)另有未验证版。CodeGeeX-13B 合成，每题仅 1–3 个测试。可从 `code` 拆出文档字符串与函数，补独立边界测试后少量使用。 | CC BY 4.0，保留署名和改动记录。数据卡未说明评测去重方法。 |
| [CodeContests](https://huggingface.co/datasets/deepmind/code_contests) · 13,328 题 · [Parquet 首片](https://huggingface.co/datasets/deepmind/code_contests/resolve/main/data/train-00000-of-00039-e991a271dbfa9925.parquet) · [共 39 片](https://huggingface.co/datasets/deepmind/code_contests/tree/main/data) | 较低优先级。按位置配对 `solutions.language` 与 `solutions.solution`，只取语言编号 3 的 Python 3 正解。仅保留能无歧义抽取纯函数、可用训练题的公开与生成用例验证的程序。 | 数据卡标 CC BY 4.0。[原仓库](https://github.com/google-deepmind/code_contests#license)区分项目代码 Apache-2.0、非代码材料 CC BY 4.0 和第三方条款。 |

## 入库与污染控制

1. 只读指定训练文件，记录版本、文件摘要、来源、题号与许可。排除评测拆分、HumanEval / MBPP 及其改写来源。盲测保持封闭，只使用已有的公开排除指纹。未经核验的来源暂存待审。
2. TACO 明示复用 APPS 与 CodeContests。先按原题 URL、规范化题面和局部变量改名后的 AST 跨库聚类，再按题族划分训练与开发集。同题多解及生成变体保留在同一侧。
3. 用项目分词器计算完整目标函数长度，保留 **< 320 token** 的样本，超长丢弃。只收签名匹配、自包含、确定性的 Python 3 函数。测试与参考解均视为不可信内容，后续复验应在禁网、限时、限内存的隔离环境进行。对合成题另补独立用例，避免参考解与测试犯同一个错误。

[CodeFeedback-Filtered-Instruction](https://huggingface.co/datasets/m-a-p/CodeFeedback-Filtered-Instruction) 和 [CodeExercises](https://huggingface.co/datasets/jinaai/code_exercises/blob/main/README.md) 均缺独立测试字段，后者还标注 CC BY-NC-SA 4.0，首轮暂不采用。
