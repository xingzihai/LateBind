# V3.3 短函数与算法题来源

**先筛 SPP 已验证文件和 BigCode 有可复验断言的题。** 两者可补充短函数。TinyPython 适合补充同一任务的不同问法，APPS 可少量补充有输入输出对的算法题。[V3.2 来源清单](DATA-PYTHON.md)另列 OpenCoder、TACO 等。以下为上游公开资料核对，入选数、实际去重率和训练增益均待测。

## 题面、参考解和测试

| 来源及上游标注的许可 | 可提取的内容 | 筛选建议 |
| --- | --- | --- |
| [SPP](https://huggingface.co/datasets/wuyetao/spp) · CC BY 4.0 | 约 3 万条已验证记录。单列 `code`，函数文档字符串含描述和 `>>>` 调用示例。无独立断言列。[示例格式](https://huggingface.co/datasets/Nan-Do/SPP_30K_reasoning_tasks/blob/main/README.md) | 只读 `SPP_30k_verified.jsonl`，整个 `train` 的 59,932 行混有未验证数据。抽取字面量参数与期望输出，独立复核边界。上游说明了内部去重，未说明对 MBPP、HumanEval 的去重。 |
| [BigCode Self-OSS-Instruct](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k) · [ODC-By](https://opendatacommons.org/licenses/by/1-0/) 适用于数据库，单条内容权利另核 | `train` 50,661 行。用 `instruction` 和已执行验证的 `response`。无独立测试列。[训练样例](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k/viewer/default/train)中 ID 685252 的题面带两条 `assert`。 | 两列分别提取代码块与断言，剔除示例和测试后再构造提示。排除生成用的 `prompt`、`seed`。[上游流程](https://github.com/bigcode-project/selfcodealign/blob/main/README-SC2INST.md)的基准去重可选，仍需独立排查。 |
| [TinyPython](https://huggingface.co/datasets/BertilBraun/TinyPython/blob/main/README.md) · Apache-2.0 | 四份 `train` 合计约 219 万条。取 `task_description` 和带类型的 `code`。生成时禁止测试，仅做结构检查。题型包括列表、字符串、字典和双列表操作。 | 先取下表单片。按 `seed.operation`、`condition`、`edge_behavior` 匹配已有训练规格，保留不同 `description_style` 的问法。先核题意，再用独立参考实现验证。相同种子不保证语义相同，大小两个版本也不能互为训练和验证集。 |
| [APPS](https://huggingface.co/datasets/codeparrot/apps/blob/main/README.md) · 镜像标注 MIT，保留原题 URL 核查上游 | 仅 `train` 5,000 题。取 `question`，解码 JSON 字符串 `solutions` 和 `input_output`。测试给出 `inputs/outputs`，无独立 `assert` 列，195 道训练题缺测试。 | 先取 `introductory` 中有 `fn_name` 且能转为独立单函数的题。缺测试、标准输入输出和超长题跳过。与 [TACO](https://huggingface.co/datasets/BAAI/TACO/blob/main/README.md) 共享来源，按原题 URL 和题意去重。 |
| 备选 [Vezora Tested Python Alpaca](https://huggingface.co/datasets/Vezora/Tested-143k-Python-Alpaca/blob/main/README.md) · Apache-2.0 标注，上游混合 | [训练样例](https://huggingface.co/datasets/Vezora/Tested-143k-Python-Alpaca)含 `instruction/input/output`，无独立断言列。作者筛过可运行性，无法由此推断算法正确。 | 仅作自然语言问法备选。含 Magicoder、Evol 等多路混合数据，先核实来源与独立测试。使用时按作者要求标注 “Filtered Using Vezora's CodeTester”。 |

## 训练文件与校验

左列为按仓库提交号固定的直链，中列为上游文件页。SHA-256 抄自文件页，未在本次资料核查中下载复算。SPP 的 Git 修订号与文件校验值分开记录。

| 训练文件直链 | 上游文件页 | 文件 SHA-256 |
| --- | --- | --- |
| [SPP · 10.4 MB](https://huggingface.co/datasets/wuyetao/spp/resolve/207e24b71fba53a5391839458773145582e269ef/SPP_30k_verified.jsonl) | [SPP_30k_verified.jsonl](https://huggingface.co/datasets/wuyetao/spp/blob/main/SPP_30k_verified.jsonl) | 文件页未公布，需取得文件后实算 |
| [BigCode · 90.1 MB](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k/resolve/356bb069eee815daa6e23e9a282eeefe1490ad44/data/train-00000-of-00001.parquet) | [train-00000-of-00001.parquet](https://huggingface.co/datasets/bigcode/self-oss-instruct-sc2-exec-filter-50k/blob/main/data/train-00000-of-00001.parquet) | `7bd6092e9940aedebe31f7049c460ba1549a920de5cb4b9bb36b0093cd51fc93` |
| [TinyPython · 134 MB](https://huggingface.co/datasets/BertilBraun/TinyPython/resolve/1b1ecba91d931ffe5d97d22300ea370499432d3b/data/qwen25_coder_7b_small.jsonl) | [qwen25_coder_7b_small.jsonl](https://huggingface.co/datasets/BertilBraun/TinyPython/blob/main/data/qwen25_coder_7b_small.jsonl) | `7793c3288a95d128614dff8bdfcfecc431ffffe245a7a8f51331ac0bedb46e80` |
| [APPS · 107 MB](https://huggingface.co/datasets/codeparrot/apps/resolve/21e74ddf8de1a21436da12e3e653065c5213e9d1/train.jsonl) | [train.jsonl](https://huggingface.co/datasets/codeparrot/apps/blob/main/train.jsonl) | `45e82ef22ed8e7c0c04d881a21b923e9dd233157896b0b8d5b3493e887499cae` |
| [Vezora · 295 MB](https://huggingface.co/datasets/Vezora/Tested-143k-Python-Alpaca/resolve/4cde7d9aa634ddecc3ecc796fa99e6a114b7edfe/143k-Tested-Python-Alpaca-Vezora.json) | [143k-Tested-Python-Alpaca-Vezora.json](https://huggingface.co/datasets/Vezora/Tested-143k-Python-Alpaca/blob/main/143k-Tested-Python-Alpaca-Vezora.json) | `95784bb1df3a64f907a42d1efe77a8d6cc8b96850192f08ca664b096c29c3bc2` |

所有候选都先与已有训练题做跨库聚类，再由隔离评测端排除与 MBPP 留出题、HumanEval 和项目保留题重合的整组。题目改写、同题多解和常量替换都算同组风险。未排查的来源按重叠未知处理。对候选仅在隔离环境复验，保留测试输入、预期值与来源供审计，训练提示中移除测试和示例答案。
